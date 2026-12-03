"""Independent text baseline operating on pooled frozen representations."""
from torch import nn

class TextMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(768,64),nn.GELU(),nn.Dropout(.15))
        self.cls=nn.Linear(64,3);self.reg=nn.Linear(64,1)
    def forward(self,x):
        h=self.shared(x);return self.cls(h),self.reg(h).squeeze(-1)

