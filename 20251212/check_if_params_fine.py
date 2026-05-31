import numpy as np

N = 1600
DX = 0.5e-6
Z = 2.5e-3
FOCAL_LENGTH = 2.1e-3
min_dist = 1e-2
APERTURE = 0.8e-3

LAMBDA = np.array([635e-9, 550e-9, 450e-9])

if __name__ == "__main__":
    if np.all(APERTURE * DX <= LAMBDA * FOCAL_LENGTH):
        print("透镜不混叠")
    else:
        print(f'DX最大为: {np.min(LAMBDA*FOCAL_LENGTH / APERTURE)}')
        print('透镜产生混叠')
    
    if np.all(2 * N * DX**2 * np.sqrt(1 / LAMBDA**2 - 1 / (4 * DX**2)) >= Z):
        print("角谱法不混叠")
    else:
        print('角谱法产生混叠', f'传播路径不大于: {np.min(2 * N * DX**2 * np.sqrt(1 / LAMBDA**2 - 1 / (4 * DX**2)))}')

    if np.all(DX >= LAMBDA / 2):
        print("角谱法无奇点")
    else:
        print('角谱法产生奇点')

    if np.all(2*DX / LAMBDA <= np.sqrt(1+4*min_dist**2/N**2/DX**2)):
        print('球面波前不混叠')
    else:
        print('球面波前混叠，减小dx或增大N')

    if np.all(N * DX**2 <= LAMBDA * FOCAL_LENGTH * min_dist / (min_dist -  FOCAL_LENGTH)):
        print('透镜加波前不混叠')
    else:
        print('透镜加波前混叠')