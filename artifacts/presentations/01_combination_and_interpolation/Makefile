# Build the Beamer talks. All LaTeX clutter goes to build/; only the PDFs land here.
#
#   make            figures (if the data or script changed) + main.pdf + main_esp.pdf
#   make main.pdf   English deck only   (make main_esp.pdf: Spanish deck only)
#   make figures    regenerate figures/ from the saved results
#   make watch      rebuild on every change (needs `entr`)
#   make clean      remove build/ and any stray LaTeX by-products
#   make distclean  clean + remove the PDFs and figures/

DOCS    := main main_esp
TEX     := pdflatex
BUILD   := build
PYTHON  := ../../../venv/bin/python
TEXFLAGS := -output-directory=$(BUILD) -interaction=nonstopmode -halt-on-error -file-line-error

DATA := ../../../ClassifierCombination/data/classifier_rp_summary.csv.gz \
        ../../../Interpolation/data/aug_plans.csv \
        ../../../ClassifierCombination/data/classifier_plans.csv \
        ../../../Interpolation/data/aug_rp_summary.csv.gz
STAMP := figures/.stamp

.PHONY: all figures watch clean distclean

all: $(DOCS:=.pdf)

$(STAMP): make_figures.py $(DATA)
	$(PYTHON) make_figures.py

figures: $(STAMP)

%.pdf: %.tex $(STAMP) | $(BUILD)
	@$(TEX) $(TEXFLAGS) $*.tex > /dev/null || (grep -A5 '^!\|:[0-9]*:' $(BUILD)/$*.log | head -30; exit 1)
	@$(TEX) $(TEXFLAGS) $*.tex > /dev/null || (grep -A5 '^!\|:[0-9]*:' $(BUILD)/$*.log | head -30; exit 1)
	@cp $(BUILD)/$*.pdf $*.pdf
	@grep -c 'Overfull' $(BUILD)/$*.log | xargs -I{} echo "built $*.pdf ({} overfull boxes, see $(BUILD)/$*.log)"

$(BUILD):
	@mkdir -p $(BUILD)

watch:
	@command -v entr > /dev/null || { echo "install entr for make watch"; exit 1; }
	ls $(DOCS:=.tex) make_figures.py | entr -c $(MAKE)

clean:
	rm -rf $(BUILD)
	rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb *.fls *.fdb_latexmk *.synctex.gz

distclean: clean
	rm -rf $(DOCS:=.pdf) figures
