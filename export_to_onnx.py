import torch
import torch.onnx
import os
from unet_model import AttentionUNet

def export_model():
    WEIGHTS_FILE = "segmentation_model.pth"
    ONNX_FILE = "agri_brain_optimized.onnx"
    IMG_SIZE = 160

    print(f"Step 1: Checking for weights file '{WEIGHTS_FILE}'...")
    if not os.path.exists(WEIGHTS_FILE):
        print(f"❌ ERROR: Cannot find {WEIGHTS_FILE}. Check your file name!")
        return

    print("Step 2: Loading Attention U-Net architecture...")
    model = AttentionUNet(in_channels=3, out_channels=1)
    
    print("Step 3: Loading trained weights into architecture...")
    try:
        model.load_state_dict(torch.load(WEIGHTS_FILE, map_location="cpu"))
    except Exception as e:
        print(f"❌ ERROR loading weights (Architecture mismatch?): {e}")
        return

    model.eval() 

    print(f"Step 4: Creating dummy input tensor (1, 3, {IMG_SIZE}, {IMG_SIZE})...")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE) 

    print("Step 5: Exporting to ONNX format...")
    try:
        torch.onnx.export(
            model,                      
            dummy_input,                
            ONNX_FILE,                  
            export_params=True,         
            opset_version=18,           
            do_constant_folding=True,   
            input_names=['camera_input'], 
            output_names=['crop_mask']    
        )
        print(f"✅ MASSIVE SUCCESS! Model exported to: {ONNX_FILE}")
    except Exception as e:
        print(f"❌ ONNX EXPORT FAILED: {e}")

if __name__ == "__main__":
    export_model()