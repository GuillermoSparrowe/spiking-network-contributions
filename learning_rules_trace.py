# -*- coding: utf-8 -*-
"""
@author: Akito Morita
"""


import time

import torch
import sys
import numpy as np
from membraneStats import update_membrane_info
import matplotlib.pyplot as plt
from setting_save_file import save_image


def normalize(weight, norm, exponent):
    assert (
        exponent >= 1
    ), "weight normalize exponent must be greater than or equal to 1."

    if exponent == 1:
        weight_pow = torch.abs(weight)
    else:
        weight_pow = torch.pow(torch.abs(weight), exponent)

    weight_pow_sum = torch.sum(weight_pow, dim=0, keepdim=True)

    if exponent == 2:
        weight_pow_sum = torch.sqrt(weight_pow_sum)

    weight *= norm / weight_pow_sum

import torch

class LTPiRule:
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1.0,
        device: str = "cpu",
    ):
        
        self.dt = dt
        self.pre_layer_height = pre_layer_height
        self.pre_layer_width = pre_layer_width
        self.post_layer_height = post_layer_height
        self.post_layer_width = post_layer_width
        self.batch_size = batch_size
        self.pre_n_channels = pre_n_channels
        self.post_n_channels = post_n_channels
        self.device = device
        self.window = params["window"]

        self.learning_rateI = params["learning rate Increase"] 
        self.learning_rateD = params["learning rate Decrease"]

        self.threshold = params["threshold1"]
        self.thresholdU = params["thresholdUp"]
        self.thresholdL = params["thresholdDown"]
        self.a = params["a"]

        self.no_self_inhibition_mask = ~torch.eye(pre_layer_height * pre_layer_width, device=device, dtype=torch.bool)

        #Initialice spike time
        self.spike_times_post = None
        self.spike_times_pre = None
        self.time_diff=None
        self.i = 0

        self.max_value = params["max value"]
        self.min_value = params["min value"]

        self.x_pre = torch.zeros((batch_size, pre_n_channels, pre_layer_height, pre_layer_width), dtype=torch.float64, device=device)
        self.x_post = torch.zeros((batch_size, post_n_channels, post_layer_height, post_layer_width), dtype=torch.float64, device=device)

        
    
    def update(self, weight, spike_pre, spike_post, membrane=None,time_pre = None,neurons = None):   

        time_post = neurons.last_spike_times
        v_th = neurons.v_th
        theta4 = neurons.theta.to(torch.float64) 
        #Moving LTPi thresholds
        Ou = torch.as_tensor(self.thresholdU, dtype=torch.float64, device=self.device) + (self.a * theta4)
        Ol = torch.as_tensor(self.thresholdL, dtype=torch.float64, device=self.device) + (self.a * theta4)
        Ou = Ou.view(1, -1)
        Ol = Ol.view(1, -1)


        if isinstance(spike_pre, int) and spike_pre == 0:
            spike_pre = torch.zeros(
            (self.batch_size, self.pre_n_channels, self.pre_layer_height, self.pre_layer_width),
            device=self.device,
            dtype=torch.bool  # float or bool
        ) 
        else: spike_pre = spike_pre.bool()

        # Flatten all tensors: (B, C, H, W) → (B, N)
        spike_pre = spike_pre.view(self.batch_size, -1)      # (B, N_pre)
        membrane = membrane.view(self.batch_size, -1)        # (B, N_post)
        time_pre = time_pre.view(self.batch_size, -1)        # (B, N_pre)
        time_post = time_post.view(self.batch_size, -1)      # (B, N_post)
        no_self_mask = self.no_self_inhibition_mask.unsqueeze(0)

        #Filtering negative times
        valid_pre = (time_pre >= 0).unsqueeze(2)   # (B, N_pre, 1)
        valid_post = (time_post >= 0).unsqueeze(1) # (B, 1, N_post)
        mask_valid = valid_pre & valid_post  # (B, N_pre, N_post)

        # Condition: LTPi thresholds:
        spike_pre_exp = spike_pre.unsqueeze(2)                              # (B, N_pre, 1)
        if(self.threshold < 0):
            membrane_I = (membrane > self.threshold).unsqueeze(1)            # (B, 1, N_post)
            membrane_D = ~membrane_I                                         # (B, 1, N_post)
        else:
            membrane_I = (membrane > Ou).unsqueeze(1)
            membrane_D = (membrane < Ol).unsqueeze(1)
        
        # Condition : Time window: 
        time_diff = torch.abs(time_post.unsqueeze(1) - time_pre.unsqueeze(2))  # (B, N_pre, N_post)
        no_recent_spike = (time_diff > self.window) & mask_valid               # (B, N_pre, N_post)

        #Mask with spike pre, boolean tensor that checks that pre has fired)
        ltpi_time_mask = spike_pre_exp & no_recent_spike  # (B, N_pre, N_post)

        #Masks to see the weights we deacrease or increase
        increase_mask = ltpi_time_mask & membrane_I & no_self_mask    # (B, N_pre, N_post)
        decrease_mask = ltpi_time_mask & membrane_D & no_self_mask   # (B, N_pre, N_post)

        # Apply updates
        weight += self.learning_rateI * increase_mask.sum(dim=0).float() 
        weight -= self.learning_rateD * decrease_mask.sum(dim=0).float() 

        # Limit range
        weight.clamp_(min=self.min_value, max=self.max_value)
        weight.fill_diagonal_(0.0)
        return weight
    
    def reset(self):
        pass

    def change_batchsize(self, batch_size):
        self.batch_size = batch_size





class WithoutLearning:
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1.0,
        device: str = "cpu",
    ):
        pass

    def update(self, weight, spike_post, spike_pre, membrane,time_pre,neurons):
        pass
    def reset(self):
        pass

    def change_batchsize(self, batch_size):
        pass
class WithoutLearning2:

     def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1.0,
        device: str = "cpu",
    ):
        pass

     def update(self, weight, spike_pre, spike_post, neurons = None):
        print(spike_pre) ; sys.exit() 

     def reset(self):
        pass

     def change_batchsize(self, batch_size):
        pass


class ConstantChange:
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1.0,
        device: str = "cpu",
    ):
        self.dt = dt

        self.max_value = params["max value"]
        self.min_value = params["min value"]

        self.change_rate = params["change rate"]
        self.change_step = params["change step"]

        self.count_time = 0

    def update(self, W, spike_post, spike_pre,membrane):
        self.count_time += 1

        if self.count_time % self.change_step == 0:
            W += self.change_rate
            self.count_time = 0

    def reset(self):
        pass


class HebbianSTDP:
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1.0,
        device: str = "cpu",
    ):
        self.dt = dt
        self.pre_layer_height = pre_layer_height
        self.pre_layer_width = pre_layer_width
        self.post_layer_height = post_layer_height
        self.post_layer_width = post_layer_width
        self.batch_size = batch_size
        self.pre_n_channels = pre_n_channels
        self.post_n_channels = post_n_channels
        self.device = device

        self.time_constant_pre = params["time constant pre trace"]
        self.time_constant_post = params["time constant post trace"]
        self.learning_rate_post_trigger = params["learning rate post trigger"]
        self.learning_rate_pre_trigger = params["learning rate pre trigger"]
        self.normalization_factor = params["normalization factor"]
        self.normaze_exponent = params["normalize exponent"]
        self.max_diff = params["max diff"]
        self.rate_schedule_func = params["rate schedule function"]

        # initialize spike trace
        self.x_pre = torch.zeros(
            (batch_size, pre_n_channels, pre_layer_height, pre_layer_width),
            dtype=torch.float64,
            device=device,
        )
        self.x_post = torch.zeros(
            (batch_size, post_n_channels, post_layer_height, post_layer_width),
            dtype=torch.float64,
            device=device,
        )

        self.max_value = params["max value"]
        self.min_value = params["min value"]

        self.initial_weight = None

    def update_spike_trace(self, pre_spikes, post_spikes):
        # Update spike trace
        # self.x_pre = (
        #     self.x_pre * (1 - self.dt / self.time_constant_pre)
        #     + pre_spikes / self.time_constant_pre
        # )
        # self.x_post = (
        #     self.x_post * (1 - self.dt / self.time_constant_post)
        #     + post_spikes / self.time_constant_post
        # )
        pre_spikes = pre_spikes.to(torch.float64) ; post_spikes = post_spikes.to(torch.float64)

        self.x_pre = (
            self.x_pre * (1 - self.dt / self.time_constant_pre)
            + pre_spikes
        )
        self.x_post = (
            self.x_post * (1 - self.dt / self.time_constant_post)
            + post_spikes
        )


        pre_spikes = pre_spikes.reshape(self.batch_size, -1, 1)
        post_spikes = post_spikes.reshape(self.batch_size, 1, -1)
        x_pre_ = self.x_pre.reshape(self.batch_size, -1, 1)
        x_post_ = self.x_post.reshape(self.batch_size, 1, -1)


        # Calculate the amount of change based on the spike of the post-synaptic cell
        post_trigger_changes = self.learning_rate_post_trigger * torch.matmul(
            x_pre_, post_spikes
        )

        # Calculate the amount of change based on the spike of the pre-synaptic cell
        pre_trigger_changes = self.learning_rate_pre_trigger * torch.matmul(
            pre_spikes, x_post_
        )

        # post_trigger_changes *= pre_spikes != 1
        # pre_trigger_changes *= post_spikes != 1

        # Scheduling learning rates
        if self.rate_schedule_func is not None:
            self.learning_rate_post_trigger, self.learning_rate_pre_trigger = (
                self.rate_schedule_func(
                    self.learning_rate_post_trigger, self.learning_rate_pre_trigger
                )
            )

        return post_trigger_changes, pre_trigger_changes

    def update(self, weight, pre_spikes, post_spikes, membrane = None,time_pre = None,neurons = None):
        # Saving initial weights
        if self.initial_weight is None:
            self.initial_weight = weight.clone()

        no_connection = weight == 0

        start = time.perf_counter()
        increase_changes, decrease_changes = self.update_spike_trace(
            pre_spikes, post_spikes
        )

        # Update weights by averaging in batch direction
        # weight += torch.mean(increase_changes, dim=0)
        # weight -= torch.mean(decrease_changes, dim=0)

        # Normalization of weights
        if self.normalization_factor is not None:
            normalize(weight, self.normalization_factor, self.normaze_exponent)
        weight += torch.sum(increase_changes, dim=0)
        weight -= torch.sum(decrease_changes, dim=0)

        # To limit the amount of weight change
        if self.max_diff is not None:
            if torch.sum(weight > self.initial_weight + self.max_diff) > 0:
                weight[weight > self.initial_weight + self.max_diff] = (
                    self.initial_weight + self.max_diff
                )[weight > self.initial_weight + self.max_diff]
            if torch.sum(weight < self.initial_weight - self.max_diff) > 0:
                weight[weight < self.initial_weight - self.max_diff] = (
                    self.initial_weight - self.max_diff
                )[weight < self.initial_weight + self.max_diff]

        # # Normalization of weights
        # if self.normalization_factor is not None:
        #     normalize(weight, self.normalization_factor, self.normaze_exponent)

        # Limit the amount of the weight
        weight[weight > self.max_value] = self.max_value
        weight[weight < self.min_value] = self.min_value

        # Unbound (zero weight) does not change
        weight[no_connection] = 0

    def reset(self):
        self.x_pre = torch.zeros_like(self.x_pre)
        self.x_post = torch.zeros_like(self.x_post)

    def change_batchsize(self, batch_size):
        self.batch_size = batch_size
        self.x_pre = torch.zeros(
            (
                batch_size,
                self.pre_n_channels,
                self.pre_layer_height,
                self.pre_layer_width,
            ),
            dtype=torch.float64,
            device=self.device,
        )
        self.x_post = torch.zeros(
            (
                batch_size,
                self.post_n_channels,
                self.post_layer_height,
                self.post_layer_width,
            ),
            dtype=torch.float64,
            device=self.device,
        )


class AntiHebbianSTDP(HebbianSTDP):
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1,
        device: str = "cpu",
    ):
        super().__init__(
            batch_size,
            pre_layer_height,
            pre_layer_width,
            post_layer_height,
            post_layer_width,
            pre_n_channels,
            post_n_channels,
            params,
            dt,
            device,
        )

    def update(self, weight, pre_spikes, post_spikes,membrane):
        if self.initial_weight is None:
            self.initial_weight = weight.clone()

        no_connection = weight == 0
        decrease_changes, increase_changes = super().update_spike_trace(
            pre_spikes, post_spikes
        )

        weight += torch.mean(increase_changes, dim=0)
        weight -= torch.mean(decrease_changes, dim=0)

        if self.max_diff is not None:
            if torch.sum(weight > self.initial_weight + self.max_diff) > 0:
                weight[weight > self.initial_weight + self.max_diff] = (
                    self.initial_weight + self.max_diff
                )[weight > self.initial_weight + self.max_diff]
            if torch.sum(weight < self.initial_weight - self.max_diff) > 0:
                weight[weight < self.initial_weight - self.max_diff] = (
                    self.initial_weight - self.max_diff
                )[weight < self.initial_weight + self.max_diff]

        # Normalization of weights
        if self.normalization_factor is not None:
            normalize(weight, self.normalization_factor, self.normaze_exponent)

        weight[weight > self.max_value] = self.max_value
        weight[weight < self.min_value] = self.min_value

        weight[no_connection] = 0


class SymmetricSTDP(HebbianSTDP):
    def __init__(
        self,
        batch_size: int,
        pre_layer_height: int,
        pre_layer_width: int,
        post_layer_height: int,
        post_layer_width: int,
        pre_n_channels: int,
        post_n_channels: int,
        params: dict,
        dt: float = 1,
        device: str = "cpu",
    ):
        super().__init__(
            batch_size,
            pre_layer_height,
            pre_layer_width,
            post_layer_height,
            post_layer_width,
            pre_n_channels,
            post_n_channels,
            params,
            dt,
            device,
        )
        self.alpha = params["alpha"]

    def update(self, weight, pre_spikes, post_spikes,membrane):
        if self.initial_weight is None:
            self.initial_weight = weight.clone()

        no_connection = weight == 0
        increase_changes, decrease_changes = super().update_spike_trace(
            pre_spikes, post_spikes
        )

        pre_spikes = pre_spikes.reshape(self.batch_size, -1, 1)
        post_spikes = post_spikes.reshape(self.batch_size, 1, -1)
        x_pre_ = self.x_pre.reshape(self.batch_size, -1, 1)
        same_time_changes = self.learning_rate_post_trigger * torch.matmul(
            x_pre_, post_spikes
        )
        same_time_changes *= pre_spikes == 1
        same_time_changes *= post_spikes == 1

        weight += torch.mean(increase_changes, dim=0)
        weight += torch.mean(decrease_changes, dim=0)
        weight += torch.mean(same_time_changes, dim=0)
        weight -= self.learning_rate_pre_trigger * self.alpha

        if self.max_diff is not None:
            if torch.sum(weight > (self.initial_weight + self.max_diff)) > 0:
                weight[weight > (self.initial_weight + self.max_diff)] = (
                    self.initial_weight + self.max_diff
                )[weight > (self.initial_weight + self.max_diff)]
            if torch.sum(weight < (self.initial_weight - self.max_diff)) > 0:
                weight[weight < (self.initial_weight - self.max_diff)] = (
                    self.initial_weight - self.max_diff
                )[weight < (self.initial_weight - self.max_diff)]

        # Normalization of weights
        if self.normalization_factor is not None:
            normalize(weight, self.normalization_factor, self.normaze_exponent)

        weight[weight > self.max_value] = self.max_value
        weight[weight < self.min_value] = self.min_value

        weight[no_connection] = 0


if __name__ == "__main__":
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["figure.figsize"] = (20.0, 15.0)
    plt.rcParams["font.size"] = 30
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["xtick.major.width"] = 1
    plt.rcParams["ytick.major.width"] = 1
    plt.rcParams["xtick.major.size"] = 10
    plt.rcParams["ytick.major.size"] = 10

    dt = 1
    T = 100  # msec
    nt = round(T / dt)
    N_pre = 100
    N_post = 100
    pre_layer_height = 1
    pre_layer_width = N_pre
    post_layer_height = 1
    post_layer_width = N_post
    batch_size = 1
    pre_n_channels = nt
    post_n_channels = 2
    device = "cpu"

    params = {}
    params["time constant pre trace"] = 20
    params["time constant post trace"] = 20
    params["learning rate post trigger"] = 0.005
    params["learning rate pre trigger"] = 0.005 * 0.5
    params["weight normalization"] = None
    params["max value"] = 1e10
    params["min value"] = -1e10
    params["alpha"] = 0.001  # SymmetricSTDPのみ
    params["normalization factor"] = None
    params["normalize exponent"] = 2
    params["max diff"] = None
    params["rate schedule function"] = None

    for stdp_model in [HebbianSTDP]:
        weight = (
            torch.zeros(
                (pre_n_channels * N_pre, post_n_channels * N_post), device=device
            )
            + 1e-10
        )

        model = stdp_model(
            batch_size,
            pre_layer_height,
            pre_layer_width,
            post_layer_height,
            post_layer_width,
            pre_n_channels,
            post_n_channels,
            params,
            dt,
            device,
        )

        for t in range(nt):
            spike_pre = torch.zeros(
                (batch_size, pre_n_channels, pre_layer_height, pre_layer_width),
                device=device,
            )
            spike_pre[0, t, 0, 0] = 1

            spike_post = torch.zeros(
                (batch_size, post_n_channels, post_layer_height, post_layer_width),
                device=device,
            )
            if t == 0:
                spike_post[0, 0, 0, 0] = 1
            elif t == nt - 1:
                spike_post[0, 1, 0, 0] = 1

            model.update(weight, spike_pre, spike_post)

        weight = weight.reshape(
            pre_n_channels,
            N_pre,
            post_n_channels,
            N_post,
        )
        weight = weight.cpu().detach().numpy()

        # 結果
        delta_w = np.zeros(nt * 2)  # スパイク時間差= 0ms が重複
        delta_w[:nt] = weight[:, 0, 1, 0]  # 増加の効果
        delta_w[nt:] = weight[:, 0, 0, 0]  # 減少の効果

        delta_t = np.zeros(nt * 2)
        delta_t[:nt] = np.arange(-nt + 1, 1) * dt
        delta_t[nt:] = np.arange(0, nt) * dt

        # 描画
        plt.plot(delta_t, delta_w, label=stdp_model.__name__)

    plt.rcParams["font.size"] = 18
    plt.grid()
    plt.legend()
    plt.hlines(0, -T, T, colors="black")
    plt.xlabel("pre - post $\Delta t$ (ms)")
    plt.ylabel("$\Delta w$")
    plt.xlim(-T, T)
    plt.show()
