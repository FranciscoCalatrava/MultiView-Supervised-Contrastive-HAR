import numpy as np
import random

class Jitter:
    """Add random noise to the signal."""
    def __init__(self, sigma=0.01, seed = 42):
        self.sigma = sigma
        self.seed = seed


    def __call__(self, signal):
        np.random.seed(self.seed)
        noise = np.random.normal(0, self.sigma, size=signal.shape)
        return signal + noise


class Scaling:
    """Randomly scale the signal."""
    def __init__(self, factor=0.2, seed = 42):
        self.factor = factor
        self.seed = seed


    def __call__(self, signal):
        np.random.seed(self.seed)
        scale = np.random.uniform(1 - self.factor, 1 + self.factor)
        return signal * scale


class TimeWarp:
    """Stretch or compress the time dimension."""
    def __init__(self, stretch_factor=0.2, seed = 42):
        self.stretch_factor = stretch_factor
        self.seed = seed

    def __call__(self, signal):
        np.random.seed(self.seed)
        length = signal.shape[0]
        indices = np.arange(0, length, self.stretch_factor)
        warped_signal = np.interp(indices, np.arange(length), signal)
        return warped_signal[:length]


class TriaxialRotation:
    """This will apply a rotation to a triaxial signal"""

    def __init__(self, seed = 42, verbose = False):
        self.seed = seed
        self.verbose = verbose

    def _get_rotation_matrix(self, angles, axes):

        """
            Get the rotational matrix corresponding to a rotation of (angle) radian around the axes

            Reference: the Transforms3d package - transforms3d.axangles.axangle2mat
            Formula: http://en.wikipedia.org/wiki/Rotation_matrix#Axis_and_angle
            """
        axes = axes / np.linalg.norm(axes, ord=2, axis=1, keepdims=True)
        # print(axes)
        x = axes[:, 0];
        y = axes[:, 1];
        z = axes[:, 2]
        c = np.cos(angles)
        s = np.sin(angles)
        C = 1 - c

        xs = x * s;
        ys = y * s;
        zs = z * s
        xC = x * C;
        yC = y * C;
        zC = z * C
        xyC = x * yC;
        yzC = y * zC;
        zxC = z * xC

        m = np.array([
            [x * xC + c, xyC - zs, zxC + ys],
            [xyC + zs, y * yC + c, yzC - xs],
            [zxC - ys, yzC + xs, z * zC + c]])
        matrix_transposed = np.transpose(m, axes=(2, 0, 1))

        return matrix_transposed

    def __call__(self, signal):
        assert signal.shape[0] == 6 ## We must have a triaxial signal with the  shape [batch, channels, window]
        np.random.seed(self.seed)
        random.seed(self.seed)
        axes = np.random.uniform(low=-1, high=1, size=(1, 3))
        angles = np.random.uniform(low=0.0, high=2*np.pi, size=1)
        # print(f"THe axes are {axes}")
        rotation_matrix = self._get_rotation_matrix(angles, axes)
        rotated_signal_acceleration = np.matmul(rotation_matrix,signal[0:3,:])  # (3,3) x (3,window) -> (3,window)
        rotated_signal_gyroscope = np.matmul(rotation_matrix,signal[3:6, :])  # (3,3) x (3,window) -> (3,window)
        # print(rotated_signal_acceleration.shape)

        # print("The rotatef signal acceleration is ", rotated_signal_acceleration.shape)
        rotated_signal = np.concatenate((np.squeeze(rotated_signal_acceleration), np.squeeze(rotated_signal_gyroscope)), axis=0)
        return rotated_signal


