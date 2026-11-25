CXX      := mpicxx
CXXFLAGS := -O3 -std=c++20
LDFLAGS  :=

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    BREW_PREFIX := $(shell brew --prefix)
    CXXFLAGS += -I$(BREW_PREFIX)/include -I$(BREW_PREFIX)/include/eigen3
    LDFLAGS  += -L$(BREW_PREFIX)/lib -lfftw3
else
    # Linux (Ubuntu / Debian)
    CXXFLAGS += -I/usr/include/eigen3 -I/usr/local/include/eigen3
    LDFLAGS  += -lfftw3 -lm
endif

SRCS   := $(wildcard *.cpp)
OBJS   := $(SRCS:.cpp=.o)
TARGET := solver

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $(TARGET)
	rm -f $(OBJS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

