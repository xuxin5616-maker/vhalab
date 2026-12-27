"""Build the three-expert release from native photographs in a new folder."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("multi",2)
