# geodesic-gl: the GLSL needs no build. This builds and runs the CPU checks,
# and serves the WebGL2 demo.
CC = gcc
CFLAGS = -std=c99 -Wall -Wextra -O2

ifeq ($(OS),Windows_NT)
    EXE = .exe
else
    EXE =
endif

TEST = tests/test$(EXE)
CSRC = c/dual.c c/geodesic.c c/metrics.c
CHDR = c/dual.h c/geodesic.h c/metrics.h

test: $(TEST)
	./$(TEST)

$(TEST): tests/test.c $(CSRC) $(CHDR)
	$(CC) $(CFLAGS) tests/test.c $(CSRC) -o $@ -lm

# browsers won't fetch shader files from file://, so serve the repo
serve:
	python -m http.server 8000

clean:
	rm -f $(TEST)

.PHONY: test serve clean
