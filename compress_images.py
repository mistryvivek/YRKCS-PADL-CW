import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=8, stride=2, padding=3),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(),

            nn.Conv2d(in_channels=8, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),

            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(),

            nn.Flatten(),
            nn.Linear(in_features=256*6*5, out_features=100),
            nn.BatchNorm1d(100),
            nn.LeakyReLU(),
            nn.Linear(in_features=100, out_features=32),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.encoder(x)

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.decoder = nn.Sequential(
            nn.Linear(in_features=32, out_features=100),
            nn.BatchNorm1d(100),
            nn.LeakyReLU(),
            nn.Linear(in_features=100, out_features=256*6*5),
            nn.BatchNorm1d(256*6*5),
            nn.LeakyReLU(),

            nn.Unflatten(dim=1, unflattened_size=(256, 6, 5)),

            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=32, out_channels=8, kernel_size=8, stride=2, padding=3, output_padding=1),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(in_channels=8, out_channels=1, kernel_size=3, stride=2, padding=2, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, latent):
        return self.decoder(latent)

def encode(images):
   # Determine which device the input tensor is on
   device = torch.device("cuda" if images.is_cuda else "cpu")

   model = Encoder() # Add your model init parameters here if you have any
   # Move to same device as input
   model = model.to(device)
   # Load network weights
   model.load_state_dict(torch.load('encoder_model.pth',map_location=torch.device(device)))
   # Put model in evaluation mode
   model.eval()
   
   with torch.no_grad():
       # Pass inputs to model
       latent = model(images)

   # Return predicted class
   return latent

def decode(latents):
    # Determine which device the input tensor is on
    device = torch.device("cuda" if latents.is_cuda else "cpu")

    model = Decoder()  # Add your model init parameters here if you have any
    # Move to same device as input
    model = model.to(device)
    # Load network weights
    model.load_state_dict(torch.load('decoder_model.pth', map_location=torch.device(device)))
    # Put model in evaluation mode
    model.eval()

    with torch.no_grad():
        # Pass inputs to model
        decompressed_images = model(latents)

    # Return decompressed images.
    return decompressed_images
