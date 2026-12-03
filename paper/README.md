# Paper drafts

Target venue: ACM Transactions on Evolutionary Learning and Optimization (TELO), which follows the ACM Policy on
Authorship, the ACM Peer Review Policy and its own author guidelines (https://dl.acm.org/journal/telo/author-guidelines).
What matters for the drafts:

- **Double-blind review.** The submission is anonymized: no names, affiliations or links to the repository.
- **Reproducibility.** TELO expects reproducibility artifacts, such as the code uploaded to Zenodo, anonymized for
  review.
- **Generative AI.** It cannot be an author. AI used only to help write the text no longer has to be disclosed, while
  AI used in the research itself (code, analysis, figures) is reported in the method. The named authors are
  responsible for all content, including accuracy, citations and plagiarism.
- **Format.** ACM asks for review manuscripts in a single column, `\documentclass[manuscript]{acmart}`.

The GECCO 2027 rules below were a trial and are kept for reference. The sections are drafted here in Markdown for
review on GitHub and are moved to Overleaf once the text is stable.

## Format rules

From the ACM `acmart` template documentation and the GECCO 2027 call for papers (sources at the end). They are
GECCO's rules, including those on generative AI. For TELO, the summary above applies.

- **Template.** ACM `acmart` class with the `sigconf` format, which is the default for proceedings. The GECCO 2027
  call gives the header `\documentclass[dvipsnames, format=sigconf, anonymous=true, review=true]{acmart}`. Check it
  against the template before starting the Overleaf project. Do not load `lmodern` or `ltimes`, since the class
  requires the Libertine fonts.
- **Length.** Full papers have at most 8 pages, excluding references. Anything beyond that goes into supplementary
  material. Poster-only papers have at most 4 pages, including references.
- **Dates.** The abstract is due on 18 January 2027 and the full paper on 25 January 2027, with no extension.
- **Abstract.** Mandatory, at most 200 words, and written without citations.
- **Double-anonymous review.** The paper must not contain names, affiliations, acknowledgments or self-referential
  language. Supplementary material must be anonymized too. Do not name or link the GitHub repository in the text.
  arXiv preprints are allowed.
- **Code.** New in 2027, GECCO expects source code that reproduces the main results, submitted for the
  reproducibility check.
- **CCS concepts and keywords.** ACM requires both for papers longer than two pages. Generate the CCS block with the
  tool at https://dl.acm.org/ccs and paste it, never type it by hand. Keywords are a comma-separated list.
- **Citations.** ACM uses numbered citations by default, with `\bibliographystyle{ACM-Reference-Format}`. In the
  drafts, `\citet{key}` is used when the authors are part of the sentence and renders as "Mothilal et al. [12]".
  `\cite{key}` is used for parenthetical citations and renders as "[12]". ACM asks for full first names and for the
  DOI of each reference whenever one exists.
- **Sections.** Use numbered `\section` and `\subsection` commands. ACM does not allow headings simulated by bold or
  italic text at the start of a paragraph.
- **Figures.** Captions go below the figure. Every figure that is not purely decorative needs a `\Description{...}`
  with alt text, in plain text under 2000 characters, that does not repeat the caption.
- **Acknowledgments and appendices.** Use the `acks` environment, which the class omits in anonymous mode, and start
  appendices with `\appendix`.
- **Generative AI.** These are the ACM and GECCO rules as stated in the call.
  - Any AI used in the research itself (code, experiment design, analysis, figures) is described in detail in the
    Methods section.
  - AI used to help with the writing is declared in the Acknowledgments, naming the tool and how it was used.
  - Text generated wholesale is not allowed, especially in the related work, and can lead to desk rejection.
  - Hallucinated or misused references can also lead to desk rejection.
- **Spelling.** The drafts use American English, to match the title. This is our choice, not a rule found in the
  sources.

## Moving to Overleaf

1. Create the project from the ACM `acmart` template and set the TELO review format,
   `\documentclass[manuscript, anonymous, review]{acmart}` (single column, anonymized for double-blind review).
2. Upload `references.bib` and end the document with `\bibliographystyle{ACM-Reference-Format}` and
   `\bibliography{references}`.
3. Put the abstract in `\begin{abstract} ... \end{abstract}` before `\maketitle`, the generated CCS commands after it,
   and the keywords in `\keywords{...}`.
4. Paste each section. Turn every `## n Title` heading into `\section{Title}`, delete the HTML comments (`<!-- -->`),
   which are review notes, and keep the `$...$` math and the citation commands as they are. Replacing the space before
   each `\cite` with `~` keeps the number on the same line as the word before it. The drafts leave this out because a
   tilde can render as strikethrough on GitHub.

## Sources

- ACM `acmart` template and its documentation (`samples/samples.dtx`, `acmart.dtx`): https://github.com/borisveytsman/acmart
- GECCO 2027 call for papers: https://gecco-2027.sigevo.org/Call%2bfor%2bPapers
- GECCO 2027 tracks: https://gecco-2027.sigevo.org/Tracks
- ACM author submission page, which could not be read automatically: https://www.acm.org/publications/authors/submissions
