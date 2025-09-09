import torch
from ECGBertEncoder import ECGTransformerEncoder
from NeuralODE import NeuralODEBlock
from train_encoder import ECGPredictionHead
from FNONeuralODE import FNOResNetBlock

@torch.no_grad()
def inference_ecg(ecg, t0, t, encoder, ode, decoder):
    _, z_t0_tokens = encoder(ecg)            # [B, P, D]
    z_t = ode(z_t0_tokens, t0, t)            # [B, P, D]
    ecg_t = decoder(z_t)                     # [B, P, 10, 12]
    return ecg_t

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load models
    encoder = ECGTransformerEncoder(input_dim=12, hidden_dim=768).to(device)
    encoder.load_state_dict(torch.load("ecg_encoder_pretrained.pt", map_location=device))
    encoder.eval()

    ode = FNOResNetBlock(latent_dim=768).to(device)
    ode.load_state_dict(torch.load("FNO_neural_ode_trained.pt", map_location=device))
    ode.eval()

    decoder = ECGPredictionHead(embedding_dim=768, patch_size=10, num_leads=12).to(device)
    decoder.load_state_dict(torch.load("ecg_prediction_head.pt", map_location=device))
    decoder.eval()

    # Create dummy input
    B = 8
    ecg = torch.rand(B, 5000, 12).to(device)
    t0 = torch.rand(B).to(device) * 50 + 10      # e.g., age between 10 and 60
    t = t0 + torch.rand(B).to(device) * 10       # predict some years ahead

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True
    ) as prof:
        pred_ecg = inference_ecg(ecg, t0, t, encoder, ode, decoder)

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))

if __name__ == "__main__":
    main()
