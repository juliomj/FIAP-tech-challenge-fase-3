"""Exceções do modelo; nenhuma mensagem deve conter texto clínico."""


class ModelLoadError(Exception):
    """Artefato ausente, corrompido, incompatível ou reprovado no auto-teste."""


class ModelUnavailableError(Exception):
    """O modelo não está carregado; a aplicação não está pronta para inferir."""


class UnclassifiableTextError(ValueError):
    """Texto sem nenhum termo reconhecido pelo modelo."""
