from lock import selection,verify_lock,seal,filehash,time,check
d=verify_lock()
ns=d.pop('locked_ns')
check(d==selection() and ns<time.time_ns(),'selection')
seal('TEST_OPEN.json',dict(lock=filehash('LOCK.json'),opened_ns=time.time_ns()))
