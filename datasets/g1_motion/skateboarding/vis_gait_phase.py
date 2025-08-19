import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.distributions.normal import Normal

def smooth_phase_indicator(phase, offset, ratio=0.5, kappa=0.02):
    smoothing_cdf_start = Normal(0, kappa).cdf
    a = smoothing_cdf_start(phase + offset)
    b = 1 - smoothing_cdf_start(phase - ratio + offset)
    c = smoothing_cdf_start(phase - 1 + offset)
    d = 1 - smoothing_cdf_start(phase - ratio - 1 + offset)
    return 1.0 - (a * b + c * d)

# 生成相位数据
phases = torch.linspace(0, 2, 1000)  # 两个周期

# 创建画布
plt.figure(figsize=(15, 10))

# 1. 固定ratio=0.5，变化kappa
plt.subplot(2, 2, 1)
for kappa in [0.01, 0.02, 0.05, 0.1]:
    output = smooth_phase_indicator(phases, offset=0, ratio=0.5, kappa=kappa)
    plt.plot(phases.numpy(), output.numpy(), label=f'κ={kappa}')
plt.title('不同kappa值的效果 (ratio=0.5)')
plt.xlabel('Phase')
plt.ylabel('Output')
plt.legend()
plt.grid(True)

# 2. 固定kappa=0.02，变化ratio
plt.subplot(2, 2, 2)
for ratio in [0.2,]:
    output = smooth_phase_indicator(phases, offset=0, ratio=ratio, kappa=0.02)
    plt.plot(phases.numpy(), output.numpy(), label=f'ratio={ratio}')
    plt.plot(phases.numpy(), 1-output.numpy(), label=f'1-ratio={ratio}')
plt.title('不同ratio值的效果 (κ=0.02)')
plt.xlabel('Phase')
plt.ylabel('Output')
plt.legend()
plt.grid(True)

# 3. 左右腿相位对比
plt.subplot(2, 2, 3)
left_leg = smooth_phase_indicator(phases, offset=0, ratio=0.5, kappa=0.02)
right_leg = smooth_phase_indicator(phases, offset=0.5, ratio=0.5, kappa=0.02)
plt.plot(phases.numpy(), left_leg.numpy(), label='Left leg (offset=0)')
plt.plot(phases.numpy(), right_leg.numpy(), label='Right leg (offset=0.5)')
plt.title('左右腿相位对比 (ratio=0.5, κ=0.02)')
plt.xlabel('Phase')
plt.ylabel('Output')
plt.legend()
plt.grid(True)

# 4. 3D可视化展示ratio和kappa的影响
plt.subplot(2, 2, 4)
ratios = np.linspace(0.2, 0.8, 10)
kappas = np.linspace(0.01, 0.1, 10)
X, Y = np.meshgrid(ratios, kappas)
Z = np.zeros_like(X)

phase_point = 0.25  # 选择一个特定相位点
for i in range(len(ratios)):
    for j in range(len(kappas)):
        val = smooth_phase_indicator(torch.tensor(phase_point), 
                                    offset=0, 
                                    ratio=ratios[i], 
                                    kappa=kappas[j])
        Z[j,i] = val.item()

contour = plt.contourf(X, Y, Z, levels=20, cmap='viridis')
plt.colorbar(contour)
plt.title(f'Output at phase={phase_point}')
plt.xlabel('Stance Ratio')
plt.ylabel('Kappa')
plt.grid(True)

plt.tight_layout()
plt.show()