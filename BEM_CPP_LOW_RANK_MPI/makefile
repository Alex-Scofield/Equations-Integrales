BREW_PREFIX := $(shell brew --prefix)

CXX := mpicxx
# 1. Retrait de -Wall et -Wextra pour ne plus voir les warnings
CXXFLAGS := -O3 -std=c++20 -I$(BREW_PREFIX)/include -I$(BREW_PREFIX)/include/eigen3
LDFLAGS := -L$(BREW_PREFIX)/lib -lfftw3

SRCS := *.cpp
OBJS := $(SRCS:.cpp=.o)
TARGET := solver

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $(TARGET)
	rm -f $(OBJS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)