"""Manual 9B transfer from the fixed source training to two fresh VisA cohorts."""
if __name__=="__main__":
    import sys
    sys.dont_write_bytecode = True
    from a_check_gpu import experiment
    experiment("transfer",3)
