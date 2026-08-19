def call_counter(func):
    def helper(x):
        helper.calls += 1
        return func(x)
    helper.calls = 0
    return helper

def my_decorator(fn):
    print("Decorator was called")
    return fn

@call_counter
@my_decorator
def succ(n):
    if n <= 1:
        return 1
    return succ(n - 1) + succ(n - 2)

if __name__ == '__main__':
    for i in range(10):
        print(succ(i))
    print(succ.calls)
