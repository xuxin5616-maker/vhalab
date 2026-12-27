"""Train the small alignment gate on four source products with a frozen 9B model."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("offline",2)
