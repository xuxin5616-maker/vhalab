"""Run the frozen-model normal-reference ablation in a new output directory."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("paths",2)
