# bmi_calculator.py
# Lecture L0.2 output. Run with: python bmi_calculator.py
#
# input() always returns a string, so each value is converted to float
# before it is used in arithmetic.

weight_kg = float(input("Enter your weight in kg: "))
height_m = float(input("Enter your height in meters: "))

bmi = weight_kg / (height_m ** 2)
is_healthy_range = 18.5 <= bmi <= 24.9

print(f"Weight: {weight_kg:.1f} kg")
print(f"Height: {height_m:.2f} m")
print(f"BMI:    {bmi:.2f}")
print(f"Healthy range (18.5 - 24.9): {is_healthy_range}")
