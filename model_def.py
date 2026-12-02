import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        # x: (batch, sensors, features); a_norm: (sensors, sensors)
        return F.relu(self.linear(torch.matmul(a_norm, x)))


class GCNLSTM(nn.Module):
    """GCN spatial encoder + shared LSTM temporal encoder."""
    def __init__(self, num_sensors=307, gcn_hidden=16, lstm_hidden=64):
        super().__init__()
        self.num_sensors = num_sensors
        self.gcn = GCNLayer(1, gcn_hidden)
        self.lstm = nn.LSTM(gcn_hidden, lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, 1)

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        # x: (batch, time, sensors, 1)
        batch_size, seq_len, num_sensors, _ = x.shape
        spatial_features = [
            self.gcn(x[:, t, :, :], a_norm) for t in range(seq_len)
        ]
        h = torch.stack(spatial_features, dim=1)  # (B,T,N,gcn_hidden)
        h = h.permute(0, 2, 1, 3).reshape(
            batch_size * num_sensors, seq_len, -1
        )
        output, _ = self.lstm(h)
        prediction = self.fc(output[:, -1, :])
        return prediction.reshape(batch_size, num_sensors, 1)
