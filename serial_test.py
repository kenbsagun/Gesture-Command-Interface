import serial
import time

connection = serial.Serial("COM6", 115200, timeout=1)
time.sleep(2)

connection.write(b"green\n")
connection.flush()

print("Sent green to COM6")

time.sleep(2)
connection.close()