import torch
import torch.nn as nn
import pickle
import numpy as np

class WaistCircumferenceMLP(nn.Module):
    def __init__(self, inputSize, hiddenSize):
        super(WaistCircumferenceMLP, self).__init__()
        self.linear1 = nn.Linear(inputSize, hiddenSize // 2)
        self.relu = nn.LeakyReLU()
        self.linear2 = nn.Linear(hiddenSize // 2, hiddenSize)
        self.linear3 = nn.Linear(hiddenSize, 1)

    def forward(self, x):
        y = self.linear1(x)
        y = self.relu(y)
        y = self.linear2(y)
        y = self.relu(y)
        y = self.linear3(y)
        return y

def predict(measurements):
   # Determine which device the input tensor is on
   device = torch.device("cuda" if measurements.is_cuda else "cpu")

   model = WaistCircumferenceMLP(6, 32) # Add your model init parameters here if you have any
   # Move to same device as input
   model = model.to(device)
   # Load network weights
   model.load_state_dict(torch.load('waist_circumference_model.pth',map_location=torch.device(device)))
   # Put model in evaluation mode
   model.eval()

   # Optional: do whatever preprocessing you do on the inputs
   # if not included as tranformations inside the model
   measurements_np = measurements.cpu().numpy()  # Convert to NumPy for preprocessing

   measurements_num = measurements_np[:, :-1].astype(np.float32)
   measurements_cat = measurements_np[:, -1:]
   
   with open('q4_scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)
    measurements_num_scaled = scaler.transform(measurements_num)

   with open('q4_encoder.pkl', 'rb') as encoder_file:
    encoder = pickle.load(encoder_file)
    measurements_cat_scaled = encoder.transform(measurements_cat)
    
   measurements_preprocessed = np.concatenate([measurements_num_scaled, measurements_cat_scaled], axis=1)
   measurements_tensor = torch.from_numpy(measurements_preprocessed).float().to(device)
   
   with torch.no_grad():
       # Pass inputs to model
       predicted_waists = model(measurements_tensor)

   # Return predicted waist measurements
   return predicted_waists
