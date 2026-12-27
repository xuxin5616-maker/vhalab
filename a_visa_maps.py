"""Build independent 0-shot and 1-shot maps in a new directory from original RGB."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("rebuild",3)
