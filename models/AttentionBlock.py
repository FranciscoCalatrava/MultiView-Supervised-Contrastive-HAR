import torch
import torch.nn as nn
import torch.nn.functional as F

class SensorAttention(nn.Module):
    def __init__(self, d_model, d_hidden):
        """
        d_model: dimension of each sensor latent
        d_hidden: hidden dimension in the attention MLP (e.g. 128)
        """
        super().__init__()
        self.W = nn.Linear(d_model, d_hidden)  # for the tanh transform
        self.v = nn.Linear(d_hidden, 1, bias=False)  # for the final score
        # Alternatively, you can define a bias in v if you like.

    def forward(self, Z):
        """
        Z: shape (batch_size, S, d_model)
           Z[:, s, :] is the latent for sensor s.

        returns: z_fused of shape (batch_size, d_model)
        """
        # 1) Nonlinear transform
        #    shape after W -> (batch_size, S, d_hidden)
        score_hidden = torch.tanh(self.W(Z))
        
        # 2) Compute unnormalized scores
        #    shape after v -> (batch_size, S, 1) => squeeze -> (batch_size, S)
        score = self.v(score_hidden).squeeze(-1)
        
        # 3) Softmax across sensors
        alpha = F.softmax(score, dim=1)  # shape (batch_size, S)
        
        # 4) Weighted sum of sensor embeddings by alpha
        #    Need to broadcast alpha from (batch_size, S) to (batch_size, S, d_model)
        alpha_expanded = alpha.unsqueeze(-1)  # shape (batch_size, S, 1)
        z_fused = torch.sum(alpha_expanded * Z, dim=1)  # shape (batch_size, d_model)
        
        return z_fused, alpha