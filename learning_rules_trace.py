# -*- coding: utf-8 -*-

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

