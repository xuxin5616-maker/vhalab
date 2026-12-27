"""Manual source training and MVTec testing of a frozen 9B model with learned channel updates."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("channels",2)
