"""FizzBuzz from 1 to 15, then filter a list of sensor readings."""

print("FizzBuzz, 1 to 15")

for n in range(1, 16):
    if n % 3 == 0 and n % 5 == 0:
        print("FizzBuzz")
    elif n % 3 == 0:
        print("Fizz")
    elif n % 5 == 0:
        print("Buzz")
    else:
        print(n)

print()

raw_readings = [45, -10, 82, 105, 67, 0, 99, -3]
clean_readings = []

for value in raw_readings:
    if 0 <= value <= 100:
        clean_readings.append(value)

rejected = len(raw_readings) - len(clean_readings)
print(f"Raw readings:   {raw_readings}")
print(f"Clean readings: {clean_readings}")
print(f"Rejected:       {rejected} of {len(raw_readings)}")
