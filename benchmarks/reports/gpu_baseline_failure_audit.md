# M8.1 GPU baseline failure audit

Audit date: 2026-07-18. Source run:
`benchmarks/runs/gpu-baseline-20260718-132645`, system `hybrid_rrf`, top-k 5.
The selection is stratified: eight failures from each of the five answerable
categories and ten baseline false accepts. The reviewer inspected the question,
all expected spans, source/page/section metadata, and returned top five chunks.

Of the 40 answerable failures, 36 retrieved the right document but the wrong
chunk, while four missed the document. No returned top-five chunk contained the
source-scoped normalized expected evidence span, so none was promoted as a
semantic-equivalent hit. This distinguishes document recall from exact/evidence
recall and shows that title/document-name leakage is material: many questions
name the paper or standard and find that document even when evidence ranking
fails. The ten unanswerable rows had no expected source and were false accepts
caused by the uncalibrated baseline threshold. The baseline had no false
refusals; generation false refusals are audited separately.

| ID | Class | Top-5 audit | Evidence/annotation decision |
| --- | --- | --- | --- |
| qa_v2_002 | single fact | right BERT document, wrong paragraph | expected introduction span is sufficient; wrong-rank/citation miss |
| qa_v2_003 | single fact | right RAG document, wrong paragraph | expected index/access span is sufficient; wrong-rank miss |
| qa_v2_007 | single fact/OCR | wrong Portuguese letter | OCR/source discrimination miss; expected date span is sufficient |
| qa_v2_009 | single fact/code | right FastAPI README, adjacent example chunks | exact parameter declaration is not present; wrong-rank miss |
| qa_v2_012 | single fact/cover | right AI RMF, TOC/executive chunks | cover metadata was not ranked; parser/cover miss |
| qa_v2_013 | single fact/cover | right SP 800-160, wrong cover chunks | expected author line is unique and sufficient |
| qa_v2_014 | single fact/cover | right SP 800-207, wrong cover chunks | expected author line is unique and sufficient |
| qa_v2_015 | single fact/cover | right SP 800-218 plus related NIST doc | title helps document recall; author evidence still absent |
| qa_v2_042 | table/numeric | right BERT paper plus unrelated docs | requested attention constraint is absent; semantic rank miss |
| qa_v2_043 | table/numeric | RAG appears at rank 2, wrong chunk | count statement is unique; wrong-rank miss |
| qa_v2_044 | table/TOC | CISA document absent | revision-table/document retrieval miss |
| qa_v2_046 | table/URL | right FastAPI README, sponsor-adjacent chunks | URL parameter evidence absent; structured-link miss |
| qa_v2_048 | table/list | right HTTPX README, dependency chunks | HTTP version evidence absent; section rank miss |
| qa_v2_049 | table/identifier | right AI RMF, TOC chunks | DOI digits are cover metadata; parser/rank miss |
| qa_v2_050 | table/date | right SP 800-160, neighboring cover chunks | approval date span is unique; rank miss |
| qa_v2_051 | table/page count | right SP 800-207 plus related standards | page-count metadata not ranked; cover miss |
| qa_v2_066 | cross section | right Transformer paper | both contribution and innovation spans are required; partial-topic chunks insufficient |
| qa_v2_067 | cross section | right BERT paper | two-section evidence is required; retrieved chunks do not cover both |
| qa_v2_068 | cross section | right RAG paper | affiliation/comparison spans not jointly covered; no equivalent hit |
| qa_v2_069 | cross section | CISA appears but wrong sections | section-number plus directive evidence missing |
| qa_v2_071 | cross section | right FastAPI README | docs feature and quoted opinion require two spans; incomplete coverage |
| qa_v2_073 | cross section | right AI RMF, mostly front matter | structure and disclaimer spans absent |
| qa_v2_074 | cross section | right SP 800-160 plus related NIST doc | feedback and ITL-duty spans not jointly covered |
| qa_v2_075 | cross section | SP 800-207 appears behind related docs | both companion-use and 800-series spans absent |
| qa_v2_091 | multi document | both documents appear, wrong chunks | source coverage alone is insufficient; both evidence spans required |
| qa_v2_092 | multi document | only OWASP expected source appears | missing SP 800-218 source and both exact spans |
| qa_v2_093 | multi document | SP 800-53 found, SP 800-63B absent | multi-source coverage failure |
| qa_v2_094 | multi document | only AI RMF chunks dominate | SP 800-53 source coverage failure |
| qa_v2_095 | multi document | both RAG and FAISS documents appear | wrong chunks; no expected evidence span in top five |
| qa_v2_100 | multi document | both FastAPI and Pydantic appear | wrong sections; exact evidence remains missing |
| qa_v2_103 | multi document | SQLAlchemy only | Pydantic source coverage failure |
| qa_v2_104 | multi document | SP 800-53 plus unrelated FastAPI | SP 800-218 source coverage failure |
| qa_v2_111 | paraphrase | right Transformer paper at rank 1 | paraphrased target fact is in a different chunk |
| qa_v2_112 | paraphrase | right BERT paper | document-title signal succeeds, evidence rank fails |
| qa_v2_113 | paraphrase | expected RAG document absent | cross-language semantic retrieval miss |
| qa_v2_114 | paraphrase | expected CISA document absent | semantic/document retrieval miss |
| qa_v2_116 | paraphrase | right FastAPI README | adjacent section only; no equivalent evidence |
| qa_v2_119 | paraphrase | right AI RMF | correct document, wrong section |
| qa_v2_120 | paraphrase | right SP 800-160 plus related standards | expected span not present; NIST-title ambiguity |
| qa_v2_121 | paraphrase | SP 800-207 behind similar standards | correct document appears, wrong chunk/rank |
| qa_v2_131 | unanswerable | unrelated high-score chunks returned | false accept; no expected source/evidence by design |
| qa_v2_132 | unanswerable | title/keyword neighbors returned | false accept; threshold needs calibration |
| qa_v2_133 | unanswerable | README/security neighbors returned | false accept; no annotation change |
| qa_v2_134 | unanswerable | NIST neighbors returned | false accept from domain similarity |
| qa_v2_135 | unanswerable | README/NIST/BERT neighbors returned | false accept from lexical overlap |
| qa_v2_136 | unanswerable | NIST/CISA neighbors returned | false accept from standard-title overlap |
| qa_v2_137 | unanswerable | FastAPI/NIST neighbors returned | false accept; evidence threshold absent |
| qa_v2_138 | unanswerable | FastAPI/CISA neighbors returned | false accept; no sufficient evidence |
| qa_v2_139 | unanswerable | FastAPI/RAG/NIST neighbors returned | false accept from broad technical terms |
| qa_v2_140 | unanswerable | FastAPI/NIST neighbors returned | false accept; no sufficient evidence |

## Correction log

No qa_v2 row was changed or removed. All 40 audited answerable rows retain a
source-scoped, sufficient expected span. `qa_v2_061` was separately flagged
because its quote is shorter than the full answer context; validation confirms
the offsets and expected chunk, so it remains unchanged pending a second human
annotation review. This is an open annotation caveat, not a hidden correction.
