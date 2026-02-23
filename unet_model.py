import torch
import torch.nn.functional as F
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self,in_channel,out_channel):
        super().__init__()
        self.double_conv=nn.Sequential(
            nn.Conv2d(in_channel,out_channel,kernel_size=3,padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channel,out_channel,kernel_size=3,padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        return self.double_conv(x)

class AttentionGate(nn.Module):
    def __init__(self,F_g,F_l,F_int):
        super().__init__()

        self.W_g=nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1,stride=1,padding=0,bias=True),
                  nn.BatchNorm2d(F_int))
        
        self.W_x=nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1,stride=1,padding=0,bias=True),
                  nn.BatchNorm2d(F_int))
        
        self.psi=nn.Sequential(nn.Conv2d( F_int, 1, kernel_size=1,stride=1,padding=0,bias=True),
                  nn.BatchNorm2d(1),
                  nn.Sigmoid()
            
            )
        self.relu=nn.ReLU(inplace=True)

    def forward(self,g,x):
        g1=self.W_g(g)

        x1=self.W_x(x)

        psi=self.relu(g1 + x1)

        attention_mask = self.psi(psi)

        return x* attention_mask




    
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        
        self.down1 = DoubleConv(in_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        
        self.bottleneck = DoubleConv(512, 1024)
        
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.att4 = AttentionGate(F_g=512, F_l=512, F_int=256)
        self.up_conv4 = DoubleConv(1024, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.up_conv3 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.up_conv2 = DoubleConv(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att1 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.up_conv1 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))
        
        b = self.bottleneck(self.pool(x4))
        
        g4 = self.up4(b)
        x4_att = self.att4(g=g4, x=x4)
        d4 = torch.cat([g4, x4_att], dim=1)
        d4 = self.up_conv4(d4)
        
        g3 = self.up3(d4)
        x3_att = self.att3(g=g3, x=x3)
        d3 = torch.cat([g3, x3_att], dim=1)
        d3 = self.up_conv3(d3)
        
        g2 = self.up2(d3)
        x2_att = self.att2(g=g2, x=x2)
        d2 = torch.cat([g2, x2_att], dim=1)
        d2 = self.up_conv2(d2)
        
        g1 = self.up1(d2)
        x1_att = self.att1(g=g1, x=x1)
        d1 = torch.cat([g1, x1_att], dim=1)
        d1 = self.up_conv1(d1)
        
        logits = self.outc(d1)
        return logits



BATCH_SIZE = 1
INPUT_CHANNELS = 3 
HEIGHT = 160
WIDTH = 160

x = torch.randn(BATCH_SIZE, INPUT_CHANNELS, HEIGHT, WIDTH)

print(f"Input Shape: {x.shape}") 

model = AttentionUNet(in_channels=INPUT_CHANNELS, out_channels=1)

try:
    preds = model(x)
    print(f"Output Shape: {preds.shape}")
    
    if x.shape[2:] == preds.shape[2:]:
        print("✅ SUCCESS: Output spatial dimensions match Input!")
    else:
        print("❌ FAIL: Spatial dimensions changed!")
        
except Exception as e:
    print(f"❌ CRASHED: {e}")
    print("\nTip: Check if your Height/Width are divisible by 16!")

