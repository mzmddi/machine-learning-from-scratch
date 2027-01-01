# this file is for when the program runs natively on apple m2
# running on m2, the program can use apple's special hardware

mkdir build
cd build

cmake ../ 

make

if [ $? -ne 0 ]; then
    echo "Building the executable failed!"
    exit 1
fi

if [ -f "./ml" ]; then
clear
./ml
fi

echo " " 