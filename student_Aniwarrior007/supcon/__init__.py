"""Учебный проект SupCon: loss, модели и данные реализованы, см. ROADMAP.md."""

from .losses import CrossEntropyLoss, SimCLRLoss, SupConInLoss, SupConLoss

__all__ = ["SimCLRLoss", "SupConLoss", "SupConInLoss", "CrossEntropyLoss"]
