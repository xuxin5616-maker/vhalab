"""LLaVA-OneVision 7B, one view per image, no AnyRes or region sampling."""
from a_check_gpu import experiment


if __name__=="__main__":
    experiment("onevision",3)
