# Define the path to your file
file_path = './results/VGG8_quant_ratio.txt'

# Initialize variables to calculate the sum and count of numbers
total = 0
count = 0

# Open the file and read line by line
with open(file_path, 'r') as file:
    for line in file:
        # Convert line to float and add to total
        try:
            number = float(line.strip())
            total += number
            count += 1
        except ValueError:
            # Handles the case where conversion to float fails
            print(f"Skipping invalid line: {line.strip()}")

# Calculate the average if count is not zero
if count > 0:
    average = total / count
    print(f"Average of numbers: {average}")
else:
    print("No valid numbers found.")