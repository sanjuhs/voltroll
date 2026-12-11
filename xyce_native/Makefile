BUILD ?= $(CURDIR)/build
TRILINOS_INCLUDE ?= /usr/include/trilinos
TRILINOS_LIBS ?= -ltrilinos_epetra
KLU_INCLUDE ?= /usr/include/suitesparse
KLU_LIBS ?= -lklu
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra
CPPFLAGS += -I../native

.PHONY: test klu
test: $(BUILD)/test_epetra $(BUILD)/test_plugin.so
	VOLTROLL_LINEAR="$(abspath $(BUILD))/test_plugin.so" $(BUILD)/test_epetra

klu: $(BUILD)/klu_reference.so

$(BUILD):
	mkdir -p "$@"

$(BUILD)/test_epetra: test_epetra.cpp epetra_solve.hpp ../native/vr_host.h ../native/pattern.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I$(TRILINOS_INCLUDE) $< $(LDFLAGS) $(TRILINOS_LIBS) -ldl -o "$@"

$(BUILD)/test_plugin.so: test_epetra.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DPLUGIN -shared -fPIC $< -o "$@"

$(BUILD)/klu_reference.so: klu_reference.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I$(KLU_INCLUDE) -shared -fPIC $< $(LDFLAGS) $(KLU_LIBS) -o "$@"
