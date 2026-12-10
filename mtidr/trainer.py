"""IDR and MTIDR trainers.

Both methods share the network, the loss (equation 3), the noise construction
(equation 2) and the two-stage schedule (warm-up, then refinement). They differ
only in how the teacher that produces the pseudo-labels is updated:

* IDR   (Cheng et al., 2024): the teacher is a hard copy of the student, taken
  once at the start of every refinement epoch (equation 5).
* MTIDR (this paper): the teacher is an exponential moving average (EMA) of the
  student, updated after every optimization step (equation 6) with the
  adaptive decay schedule of equation 7, and a consistency loss
  (equations 10-12) is added during refinement.

Epochs are counted from 0. ``self.epoch`` is the index of the epoch currently
being trained, so epoch k < warmup_epoch is warm-up and k >= warmup_epoch is
refinement.
"""
import copy
import os
import random
import textwrap

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import UNet
from msssim import MSSSIM


class BaseTrainer:
    method = None

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.tc = cfg.training
        self.device = device
        self.epoch = 0
        self.iteration = 0

        self.net = UNet(in_channels=1, out_channels=1).to(device)
        init_from = self.tc.get('init_from')
        if init_from:
            # fine-tuning: student and teacher both start from a trained model
            self.net.load_state_dict(torch.load(init_from, map_location=device))
            print(f'Initialized from {init_from}')
        self.net.train()
        self.teacher = copy.deepcopy(self.net).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.criterion = {'l1': nn.L1Loss(), 'l2': nn.MSELoss()}[self.tc.loss_type]
        self.msssim = MSSSIM()
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.tc.lr,
                                           weight_decay=self.tc.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=self.tc.milestones, gamma=self.tc.gamma)

        self.ckpt_dir = os.path.join(cfg.output_dir, 'checkpoints')
        os.makedirs(self.ckpt_dir, exist_ok=True)

    # ------------------------------------------------------------------
    @property
    def in_warmup(self):
        return self.epoch < self.tc.warmup_epoch

    def draw_noise_level(self):
        """alpha ~ U[alpha_min, alpha_max], drawn once per mini-batch."""
        lo, hi = self.tc.noise_level
        return random.uniform(lo, hi)

    def task_loss(self, output, target):
        """Equation 3: ||u - v||_1 + lambda * [1 - MS-SSIM(u, v)]."""
        loss_pixel = self.criterion(output, target)
        loss_ssim = 1 - self.msssim(output, target)
        return loss_pixel + self.tc.ssim_weight * loss_ssim, loss_pixel, loss_ssim

    @torch.no_grad()
    def pseudo_label(self, raw):
        """Warm-up: the observed data. Refinement: teacher output (eq. 4 / eq. 8)."""
        if self.in_warmup:
            return raw
        return self.teacher(raw)

    # ------------------------------------------------------------------
    def end_epoch(self):
        """Advance the epoch counter, step the LR schedule and save checkpoints."""
        self.epoch += 1
        self.scheduler.step()
        if self.epoch % self.tc.save_freq == 0 or self.epoch == self.tc.total_epoch:
            self.save_checkpoint(self.epoch)
        if self.epoch == self.tc.total_epoch:
            final = os.path.join(self.cfg.output_dir, f'{self.method}.pth')
            torch.save(self.final_model().state_dict(), final)
            print(f'Final {self.method} model saved to {final}')

    def final_model(self):
        raise NotImplementedError

    def save_checkpoint(self, epoch):
        raise NotImplementedError

    def log(self, losses):
        if self.iteration % self.tc.print_freq == 0:
            stage = 'Warm-up' if self.in_warmup else 'Refinement'
            lines = [f'Method: {self.method}   Stage: {stage}   Epoch: {self.epoch}   '
                     f'Iteration: {self.iteration}   LR: {self.optimizer.param_groups[0]["lr"]:.3e}']
            lines += [f'  {k:<12s} {v:.6f}' for k, v in losses.items()]
            print(textwrap.dedent('\n'.join(lines)))


class IDRTrainer(BaseTrainer):
    """Noisier2Noise-based IDR with a hard-copy teacher (Cheng et al., 2024)."""
    method = 'IDR'

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.teacher_epoch = -1   # epoch at which the teacher was last copied

    def train_step(self, batch):
        raw, noise = batch['raw'], batch['noise']

        # Hard copy theta' <- theta at the first iteration of each refinement epoch (eq. 5)
        if not self.in_warmup and self.teacher_epoch < self.epoch:
            self.teacher.load_state_dict(self.net.state_dict())
            self.teacher_epoch = self.epoch

        labels = self.pseudo_label(raw)
        inputs = labels + self.draw_noise_level() * noise

        self.optimizer.zero_grad()
        output = self.net(inputs)
        loss, loss_pixel, loss_ssim = self.task_loss(output, labels)
        loss.backward()
        self.optimizer.step()

        losses = {'loss': loss.item(), 'loss_pixel': loss_pixel.item(),
                  'loss_msssim': loss_ssim.item()}
        self.log(losses)
        self.iteration += 1
        return losses

    def final_model(self):
        return self.net

    def save_checkpoint(self, epoch):
        path = os.path.join(self.ckpt_dir, f'IDR_epoch{epoch}.pth')
        torch.save(self.net.state_dict(), path)
        print(f'Epoch {epoch}: checkpoint saved to {path}')


class MTIDRTrainer(BaseTrainer):
    """Mean-teacher-guided IDR (MTIDR)."""
    method = 'MTIDR'

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        mc = cfg.mtidr
        self.beta0 = mc.ema_decay_init        # beta_0
        self.beta_max = mc.ema_decay_max      # beta_max
        self.w_max = mc.cons_weight_max       # w_max

    def ema_decay(self):
        """Equation 7: linear ramp from beta_0 to beta_max during warm-up, then fixed."""
        if self.in_warmup:
            return self.beta0 + (self.beta_max - self.beta0) * self.epoch / self.tc.warmup_epoch
        return self.beta_max

    def consistency_weight(self):
        """Equation 12: quadratic ramp-up over the refinement stage (0 during warm-up)."""
        if self.in_warmup:
            return 0.0
        n_refine = max(self.tc.total_epoch - self.tc.warmup_epoch, 1)
        return self.w_max * ((self.epoch - self.tc.warmup_epoch) / n_refine) ** 2

    @torch.no_grad()
    def update_teacher(self, beta):
        """Equation 6: theta'_t = beta * theta'_{t-1} + (1 - beta) * theta_t."""
        for p_t, p_s in zip(self.teacher.parameters(), self.net.parameters()):
            p_t.mul_(beta).add_(p_s.detach(), alpha=1.0 - beta)
        for b_t, b_s in zip(self.teacher.buffers(), self.net.buffers()):
            if b_t.dtype.is_floating_point:
                b_t.mul_(beta).add_(b_s, alpha=1.0 - beta)
            else:
                b_t.copy_(b_s)

    def train_step(self, batch):
        raw, noise_a, noise_b = batch['raw'], batch['noise'], batch['noise_b']

        labels = self.pseudo_label(raw)                       # eq. 8 (raw during warm-up)
        inputs_a = labels + self.draw_noise_level() * noise_a  # eq. 9, student input

        self.optimizer.zero_grad()
        output = self.net(inputs_a)
        loss_task, loss_pixel, loss_ssim = self.task_loss(output, labels)

        w = self.consistency_weight()
        loss_cons = torch.zeros((), device=self.device)
        if not self.in_warmup:
            with torch.no_grad():
                inputs_b = labels + self.draw_noise_level() * noise_b  # eq. 9, teacher input
                target_cons = self.teacher(inputs_b)
            loss_cons = F.mse_loss(output, target_cons)             # eq. 11

        loss = loss_task + w * loss_cons                            # eq. 10
        loss.backward()
        self.optimizer.step()

        beta = self.ema_decay()
        self.update_teacher(beta)

        losses = {'loss': loss.item(), 'loss_pixel': loss_pixel.item(),
                  'loss_msssim': loss_ssim.item(), 'loss_cons': loss_cons.item(),
                  'cons_weight': w, 'ema_decay': beta}
        self.log(losses)
        self.iteration += 1
        return losses

    def final_model(self):
        # The teacher is used for inference (s_hat = f_theta'(x)).
        return self.teacher

    def save_checkpoint(self, epoch):
        for name, net in (('student', self.net), ('teacher', self.teacher)):
            path = os.path.join(self.ckpt_dir, f'MTIDR_{name}_epoch{epoch}.pth')
            torch.save(net.state_dict(), path)
        print(f'Epoch {epoch}: student and teacher checkpoints saved to {self.ckpt_dir}')


def build_trainer(cfg, device):
    return {'IDR': IDRTrainer, 'MTIDR': MTIDRTrainer}[cfg.method](cfg, device)
