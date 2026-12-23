"""Tiny stand-in for the parts of SimpleITK that PyRadiomics' feature classes touch.

Used only when SimpleITK is not installed. The feature classes use it as a container
(array + spacing) and for zero-padding the shape mask; no numerics happen in it.
"""
import sys
import types

import numpy as np


class Image:
    def __init__(self, array, spacing=None):
        self.array = np.asarray(array)
        self.spacing = tuple(spacing or (1.0,) * self.array.ndim)

    def GetSize(self):
        return self.array.shape[::-1]

    def GetSpacing(self):
        return self.spacing

    def SetSpacing(self, s):
        self.spacing = tuple(s)

    def GetDimension(self):
        return self.array.ndim

    def CopyInformation(self, other):
        self.spacing = other.spacing


class ConstantPadImageFilter:
    def SetPadLowerBound(self, p):
        self.lo = list(p)

    def SetPadUpperBound(self, p):
        self.hi = list(p)

    def Execute(self, im):
        w = [(int(a), int(b)) for a, b in zip(self.lo[::-1], self.hi[::-1])]
        return Image(np.pad(im.array, w), im.spacing)


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


def install(names):
    for n in names:
        sys.modules[n] = _Stub(n)
    if "SimpleITK" in names:
        m = sys.modules["SimpleITK"]
        m.Image = Image
        m.ConstantPadImageFilter = ConstantPadImageFilter
        m.GetArrayFromImage = lambda im: im.array.copy()
        m.GetImageFromArray = lambda a: Image(a)
