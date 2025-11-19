#Logan Davis
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torchvision.utils as tvutils

# Config
nz = 100
ngf = 64
nc = 3
embedding_dim = 100
image_size = 64
device = torch.device("cpu")

# Generator Class
class ConditionalGenerator(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, embedding_dim)
        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz + embedding_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 4, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, nc, 3, 1, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        label_embed = self.label_emb(labels).unsqueeze(2).unsqueeze(3)
        input = torch.cat([noise, label_embed], 1)
        return self.main(input)


# Load Trained Model
checkpoint_path = "Files/a3ModelG.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
classes = checkpoint["classes"]
num_classes = len(classes)

netG = ConditionalGenerator(num_classes).to(device)
netG.load_state_dict(checkpoint["model_state_dict"])
netG.eval()

# Generate Image for a Label
def generate_image(class_name, truncation=0.8):
    if class_name not in classes:
        print(f"[!] Invalid class: '{class_name}'. Try again.")
        return

    label_idx = classes.index(class_name)
    label_tensor = torch.tensor([label_idx], device=device)

    # Generate truncated noise
    noise = torch.randn(1, nz, 1, 1, device=device)
    noise = torch.clamp(noise, -truncation, truncation)

    with torch.no_grad():
        fake_image = netG(noise, label_tensor).detach().cpu()

    grid = tvutils.make_grid(fake_image, padding=2, normalize=True)
    np_grid = np.transpose(grid.numpy(), (1, 2, 0))

    # Plot the image
    plt.figure(figsize=(4, 4))
    plt.title(f"Generated: {class_name}")
    plt.axis("off")
    plt.imshow(np_grid)
    plt.show()




print("Conditional GAN Image Generator")
print("Available classes:")
for c in classes:
    print(f"  - {c}")
print("Type 'exit' to quit.\n")

while True:
    choice = input("Enter class to generate: ").strip()
    if choice.lower() == "exit":
        print("Goodbye!")
        break
    generate_image(choice)

