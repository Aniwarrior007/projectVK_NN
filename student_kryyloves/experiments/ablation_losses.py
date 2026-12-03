"""
Модифицированные функции потерь для аблиционных экспериментов SupCon
Переиспользуют маски и нормализацию из student_Aniwarrior007.supcon.losses
"""
import torch
from supcon.losses import build_contrastive_masks, l2_normalize, contrastive_loss


def repulsion_only_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Только отталкивание: минимизируем сходство с негативами, игнорируем позитивы
    """
    batch_size, n_views, _ = features.shape
    positives, negatives = build_contrastive_masks(batch_size, n_views, labels, device=features.device)
    
    vectors = l2_normalize(features.reshape(-1, features.shape[-1]))
    similarities = (vectors @ vectors.T) / temperature
    
    # Берем только негативные пары, позитивы зануляем
    neg_sims = similarities.masked_fill(~negatives, 0.0)
    neg_counts = negatives.sum(dim=1).clamp(min=1)
    
    # Хотим минимизировать сходство с негативами
    loss = neg_sims.sum(dim=1) / neg_counts
    return loss.mean()


def attraction_only_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Только притяжение: максимизируем сходство с позитивами, игнорируем негативы
    """
    batch_size, n_views, _ = features.shape
    positives, _ = build_contrastive_masks(batch_size, n_views, labels, device=features.device)
    
    vectors = l2_normalize(features.reshape(-1, features.shape[-1]))
    similarities = (vectors @ vectors.T) / temperature
    
    pos_sims = similarities.masked_fill(~positives, 0.0)
    pos_counts = positives.sum(dim=1).clamp(min=1)
    
    # Хотим максимизировать сходство с позитивами -> минимизируем отрицательное сходство
    loss = -pos_sims.sum(dim=1) / pos_counts
    return loss.mean()


def anti_supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Анти-SupCon: инвертируем знак обычного SupCon
    Модель будет учиться отталкивать позитивы и притягивать негативы (проверка на коллапс)
    """
    # contrastive_loss возвращает скаляр при reduction="mean"
    return -contrastive_loss(features, labels, temperature=temperature, formulation="out", reduction="mean")


def knn_negatives_loss(features: torch.Tensor, labels: torch.Tensor, k: int = 5, temperature: float = 0.1) -> torch.Tensor:
    """
    k-Nearest Negatives: в знаменателе учитываем только top-k самых 'сложных' (ближайших) негативов
    """
    batch_size, n_views, _ = features.shape
    positives, negatives = build_contrastive_masks(batch_size, n_views, labels, device=features.device)
    
    vectors = l2_normalize(features.reshape(-1, features.shape[-1]))  # [M, D]
    similarities = vectors @ vectors.T                                # [M, M]
    
    # Маска для исключения позитивов и самой себя из topk
    self_mask = torch.eye(batch_size * n_views, dtype=torch.bool, device=features.device)
    exclude_mask = positives | self_mask
    
    # Заполняем исключаемые элементы очень маленьким числом, чтобы они не попали в topk
    sims_for_topk = similarities.masked_fill(exclude_mask, -1e9)
    
    # Находим k ближайших негативов
    actual_k = min(k, int(negatives.sum(dim=1).min().item()))
    if actual_k < 1:
        actual_k = 1
        
    _, topk_indices = torch.topk(sims_for_topk, k=actual_k, dim=1)
    
    # Создаем новую маску негативов: только top-k
    new_negatives = torch.zeros_like(negatives, dtype=torch.float32)
    new_negatives.scatter_(1, topk_indices, 1.0)
    new_negatives = new_negatives.bool() & negatives
    
    candidates = positives | new_negatives
    
    # Дальше повторяем логику contrastive_loss с новой маской candidates
    counts = positives.sum(dim=1)
    valid = counts > 0
    
    if not valid.any():
        return torch.tensor(0.0, device=features.device, requires_grad=True)
        
    row_max = similarities.masked_fill(~candidates, -torch.inf).amax(1, keepdim=True)
    centered = (similarities - row_max.detach()).masked_fill(~candidates, 0.0)
    logits = centered / temperature
    
    active_logits = logits[valid]
    active_positives = positives[valid]
    active_candidates = candidates[valid]
    
    log_denominator = torch.logsumexp(
        active_logits.masked_fill(~active_candidates, -torch.inf), dim=1
    )
    
    log_probabilities = active_logits - log_denominator[:, None]
    positive_log_probabilities = torch.where(active_positives, log_probabilities, 0.0)
    
    positive_counts = counts[valid].to(features.dtype)
    losses = -positive_log_probabilities.sum(1) / positive_counts
    
    return losses.mean()
