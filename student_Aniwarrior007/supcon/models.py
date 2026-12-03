"""Компоненты §3.1: CIFAR-encoder, MLP-проекция и отдельный classifier.

Encoder выдаёт r [N,D], projection head — z [N,128]. Classifier использует r.
По умолчанию оба выхода L2-нормированы; нормализация r отключается для ablation.
"""

from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet50


def _positive_integer(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class Encoder(nn.Module):
    """ResNet без классификатора: [N,3,32,32] -> L2-признаки [N,D].

    D=512 для resnet18 и 2048 для resnet50. Всегда weights=None: веса
    не скачиваются. freeze() отключает градиенты параметров и обновления BN.
    """

    def __init__(self, backbone: str = "resnet18", *, normalize_features: bool = True) -> None:
        super().__init__()
        if backbone == "resnet18":
            network = resnet18(weights=None)
        elif backbone == "resnet50":
            network = resnet50(weights=None)
        else:
            raise ValueError("backbone must be 'resnet18' or 'resnet50'")
        if not isinstance(normalize_features, bool):
            raise TypeError("normalize_features must be bool")
        self.normalize_features = normalize_features
        self.backbone = backbone
        self.feature_dim = network.fc.in_features
        # ImageNet-stem 7x7/stride=2 и maxpool слишком рано сжимают CIFAR 32x32.
        network.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(network.conv1.weight, mode="fan_out", nonlinearity="relu")
        network.maxpool = nn.Identity()
        network.fc = nn.Identity()
        self.network = network
        self._frozen = False

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[0] < 1 or images.shape[1:] != (3, 32, 32):
            raise ValueError("images must have nonempty shape [N,3,32,32]")
        features = self.network(images)                 # [N,D], после global average pooling
        return F.normalize(features, dim=-1, eps=1e-12) if self.normalize_features else features

    def freeze(self) -> "Encoder":
        """Заморозить параметры И BatchNorm buffers для линейной оценки."""
        self._frozen = True
        self.requires_grad_(False)
        # Старые градиенты могли остаться после контрастивного backward.
        for parameter in self.parameters():
            parameter.grad = None
        self.eval()
        return self

    def unfreeze(self) -> "Encoder":
        """Разрешить градиенты; режим обучения затем включить явным train()."""
        self._frozen = False
        self.requires_grad_(True)
        return self

    def train(self, mode: bool = True) -> "Encoder":
        # Родительский model.train() не должен повторно включить BN у frozen encoder.
        return super().train(False if self._frozen else mode)


class ProjectionHead(nn.Module):
    """MLP с одним скрытым слоем: [N,D] -> [N,H] -> [N,128] -> L2.

    По умолчанию H=D. Контрастивный loss применяется к проекции, а при
    линейной оценке эта голова не используется.
    """

    def __init__(
        self, feature_dim: int, projection_dim: int = 128, hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = feature_dim if hidden_dim is None else hidden_dim
        for name, value in (("feature_dim", feature_dim), ("projection_dim", projection_dim),
                            ("hidden_dim", hidden_dim)):
            _positive_integer(name, value)
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        self.layers = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),          # [N,D] -> [N,H]
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),       # [N,H] -> [N,P]
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] != self.feature_dim:
            raise ValueError(f"features must have nonempty shape [N,{self.feature_dim}]")
        projection = self.layers(features)              # [N,P], P=128 по умолчанию
        return F.normalize(projection, p=2, dim=-1, eps=1e-12)  # [N,P], проекция z


class SupConModel(nn.Module):
    """Encoder + projection head: [N,3,32,32] -> [N,128].

    Два views разворачиваются вызывающим кодом из [B,2,3,32,32] в [2B,3,32,32].
    Результат нужно вернуть к [B,2,128] перед передачей в контрастивный loss.
    """

    def __init__(self, backbone: str = "resnet18", projection_dim: int = 128, *,
                 normalize_encoder: bool = True) -> None:
        super().__init__()
        self.encoder = Encoder(backbone, normalize_features=normalize_encoder)
        self.head = ProjectionHead(self.encoder.feature_dim, projection_dim)

    def forward(self, images: Tensor) -> Tensor:
        features = self.encoder(images)                 # [N,D]
        return self.head(features)                      # [N,128]


class LinearClassifier(nn.Module):
    """Отдельный Linear: признаки encoder [N,D] -> logits классов [N,C].

    Не содержит projection head или softmax. Для CE нужны сырые logits.
    Encoder можно использовать как замороженным, так и обучаемым для baseline.
    """

    def __init__(self, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        _positive_integer("feature_dim", feature_dim)
        _positive_integer("num_classes", num_classes)
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.linear = nn.Linear(feature_dim, num_classes)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] != self.feature_dim:
            raise ValueError(f"features must have nonempty shape [N,{self.feature_dim}]")
        return self.linear(features)                    # [N,C], logits для CE
