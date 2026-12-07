import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMClassifier(nn.Module):
    """LSTM sequence classifier that ignores zero-padding.

    With `lengths` supplied, sequences are packed so the LSTM stops at each
    clip's true last frame, and the final hidden state (h_n) is classified.
    Without `lengths`, all sequences are assumed to be full length.

    With the defaults (dropout=0.0, bidirectional=False) this behaves like the
    original model for unpadded input.
    """

    def __init__(self, input_size, hidden_size, num_layers, output_size,
                 dropout=0.0, bidirectional=False):
        super().__init__()

        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # nn.LSTM only applies dropout between layers.
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        directions = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_size * directions, output_size)

    def forward(self, x, lengths=None):
        if lengths is not None:
            # pack_padded_sequence requires CPU lengths.
            x = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )

        _, (h_n, _) = self.lstm(x)

        if self.bidirectional:
            # Final forward state and final backward state of the top layer.
            last = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last = h_n[-1]

        return self.fc(last)
    
    
