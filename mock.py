# mock.py
# runs the full BM25 retrieval pipeline and returns a hardcoded InjuryTimeline without making any LLM calls. Useful for testing and demos without an API key.

from __future__ import annotations
import logging
from tqdm import tqdm
from models import InjuryTimeline, TimeLineEntry
from retrieval import BM25Retriever


logger = logging.getLogger(__name__)


def run_mock(retriever: BM25Retriever, question: str) -> InjuryTimeline:
    """ Runs the mock retrieval pipeline by simulating the retrieval of relevant document chunks and returning a hardcoded InjuryTimeline result """

    logger.info("Running in MOCK MODE — no LLM call will be made")
    logger.info(f"Mock mode | question='{question}'")

    print(f"\n[MOCK MODE] Question: {question}")
    print("[MOCK MODE] Running BM25 retrieval without LLM...\n")

    search_queries = [
        "accident road traffic collision 15 March 2024",
        "A&E hospital diagnosis whiplash neck back injury",
        "GP referral physiotherapy fit note work",
        "orthopaedic MRI cervical lumbar prognosis",
        "physiotherapy sessions recovery progress pain scores",
        "return to work phased absence employer",
        "driving anxiety psychological symptoms",
    ]

    logger.info(f"Mock mode | {len(search_queries)} search queries planned")

    documents_used = set()
    all_results = []

    for query in tqdm(search_queries, desc = "Searching documents", unit = "query"):
        logger.info(f"Mock search | query = '{query}'")
        results = retriever.search(query, top_k=3)
        for r in results:
            documents_used.add(r["document"])
            all_results.append(r)
            logger.debug(f"  Hit | doc = '{r['document']}' | score = {r['score']}")

    logger.info(
        f"Mock complete | queries = {len(search_queries)} | "
        f"chunks = {len(all_results)} | unique_docs = {len(documents_used)}"
    )
    logger.info(f"Documents used: {sorted(documents_used)}")

    print(f"\n[MOCK MODE] Searched {len(search_queries)} queries")
    print(f"[MOCK MODE] Retrieved {len(all_results)} chunks from {len(documents_used)} documents")
    print(f"[MOCK MODE] Documents used: {sorted(documents_used)}\n")


    timeline = [
        TimeLineEntry(
            date = "15 March 2024",
            event = "Road traffic collision — accident occurs",
            details = (
                "Mrs Doe's stationary Volkswagen Golf was struck from behind "
                "by a Ford Transit van (driven by Mr Bloggs) at approximately "
                "25–30 mph at traffic lights on the A56 Chester Road, Chorlton. "
                "Mr Bloggs admitted distraction by his dashboard. "
                "Liability assessed as resting with Vehicle 2."
            ),
            source_document = "doc_006_police_accident_report",
        ),
        TimeLineEntry(
            date = "15 March 2024 (18:42–22:15)",
            event = "A&E attendance — Manchester Royal Infirmary",
            details = (
                "Diagnosed with WAD Grade II (cervical soft tissue injury) and "
                "lumbar soft tissue injury. X-rays showed no fracture. "
                "Soft tissue swelling anterior to C5–C6. Discharged with "
                "Co-codamol and Ibuprofen. Advised to attend GP within 7 days."
            ),
            source_document = "doc_001_ae_discharge_summary",
            symptoms = "Neck pain and stiffness (immediate onset), lower back pain, headache, nausea",
        ),
        TimeLineEntry(
            date = "22 March 2024",
            event = "GP review — 7 days post-injury",
            details = (
                "Dr Feelgood reviewed Mrs Doe at Didsbury Medical Practice. "
                "Cervical flexion reduced to ~30° (normal 50°), rotation ~50° (normal 80°). "
                "Co-codamol replaced with Naproxen 250mg BD. Fit note issued — "
                "signed off work for 4 weeks (22 March – 19 April 2024). "
                "Referred for physiotherapy and orthopaedic opinion."
            ),
            source_document = "doc_002_gp_referral_letter",
            symptoms = "Neck pain 7/10, lower back pain 6/10, headaches 4–5x/week, sleep disturbed",
        ),
        TimeLineEntry(
            date = "8 April 2024",
            event = "MRI scans performed",
            details = (
                "Cervical MRI: mild posterior disc protrusion at C5/C6 (not causing "
                "canal stenosis), increased signal in paravertebral soft tissues C4–C6. "
                "Lumbar MRI: normal disc morphology, mild facet joint oedema at L4–L5 "
                "consistent with acute strain. No fracture or neural compromise."
            ),
            source_document = "doc_003_orthopaedic_report",
        ),
        TimeLineEntry(
            date = "10 April 2024",
            event = "Orthopaedic consultant examination — 26 days post-injury",
            details = (
                "Mr Boneset examined Mrs Doe. Cervical ROM: Flexion 35°, Extension 40°, "
                "Lateral flexion 25° bilat, Rotation 55° bilat. Lumbar SLR improved to 70°. "
                "Prognosis: lumbar symptoms 3–6 months; cervical 9–12 months. ~10–15% risk "
                "of longer-term intermittent cervical symptoms. CBT recommended if driving "
                "anxiety persists beyond June 2024."
            ),
            source_document = "doc_003_orthopaedic_report",
            symptoms = "Neck 6–8/10, lower back 4/10, headaches 3x/week",
        ),
        TimeLineEntry(
            date = "18 April 2024",
            event = "Physiotherapy commences — Session 1 (34 days post-RTC)",
            details = (
                "First physiotherapy session with Laura Flexmore at ActiveCare. "
                "Significant muscular guarding and deconditioning noted. Forward head posture. "
                "Manual therapy (soft tissue release, Grade II mobilisations C4–C6), "
                "cervical retraction exercises, postural education commenced."
            ),
            source_document = "doc_004_physiotherapy_notes",
            symptoms = "Neck pain 7/10, lower back 5/10",
        ),
        TimeLineEntry(
            date = "22 April – 19 May 2024",
            event = "Phased return to work",
            details = (
                "Mrs Doe began phased return on 22 April: 4 hours/day initially, "
                "increasing to 6 hours/day by early May, and full hours from 20 May 2024. "
                "Ergonomic workstation adjustments, reduced project load (2 projects from 4), "
                "client site visits temporarily removed. 23 working days lost in total prior."
            ),
            source_document = "doc_007_employer_correspondence",
        ),
        TimeLineEntry(
            date = "2 May 2024",
            event = "Physiotherapy Session 2 — 48 days post-RTC",
            details = (
                "Neck pain reduced to 6/10. Lower back improved to 3/10. "
                "Cervical ROM improving: Flexion 40°, Rotation 60°. "
                "Grade III mobilisations commenced. Good early progress noted."
            ),
            source_document = "doc_004_physiotherapy_notes",
        ),
        TimeLineEntry(
            date = "13 June 2024",
            event = "Physiotherapy Session 5 — 3 months post-RTC",
            details = (
                "Neck pain 3/10. Pain manageable and not significantly interfering with work. "
                "Driving again for short local trips (up to 20 min). Returned to walking "
                "regularly and attended first Pilates class with modifications. "
                "Lower back fully resolved. Sleep normalised."
            ),
            source_document = "doc_004_physiotherapy_notes",
            symptoms = "Neck pain 3/10, lower back fully resolved",
        ),
        TimeLineEntry(
            date = "27 June 2024",
            event = "Physiotherapy discharge — 104 days post-RTC",
            details = (
                "Neck pain 2/10 only after very long days. No headaches in 3 weeks. "
                "Driving normally for local/moderate journeys. Running again (2km jogs). "
                "Pilates weekly with no modifications. Mood 'back to feeling like myself'. "
                "Discharged with home exercise programme. GP review recommended if symptoms "
                "not fully resolved by September 2024."
            ),
            source_document = "doc_004_physiotherapy_notes",
            symptoms = "Neck pain 2/10, near-normal cervical ROM (Flexion 48°, Rotation 75°)",
        ),
    ]

    logger.info(f"Mock timeline constructed | entries = {len(timeline)}")

    return InjuryTimeline(
        claimant_name = "Jane Anne Doe",
        incident_date = "15 March 2024",
        incident_summary = (
            "Mrs Doe's stationary vehicle was struck from behind by a Ford Transit van "
            "driven by Mr Bloggs at traffic lights on the A56 Chester Road, Chorlton. "
            "Mr Bloggs admitted momentary distraction. Liability assessed as resting with "
            "Vehicle 2. Mrs Doe sustained WAD Grade II and lumbar soft tissue injuries."
        ),
        timeline = timeline,
        prognosis = (
            "Per Mr Boneset's orthopaedic report (14 April 2024): lumbar symptoms expected "
            "to resolve within 3–6 months; cervical symptoms within 9–12 months. "
            "Small risk (~10–15%) of longer-term intermittent cervical symptoms with sustained "
            "postures or heavy activity. Physiotherapy discharge (27 June 2024) confirms "
            "near-normal cervical ROM and functional recovery approaching pre-injury baseline, "
            "broadly consistent with the prognosis."
        ),
        documents_used = sorted(documents_used),
        notes = (
            "Psychological impact (driving anxiety, low mood) is documented across multiple "
            "sources but formal psychological intervention records are not present in the "
            "current document set. Financial loss calculations are based on employer "
            "correspondence and may require payroll records to verify."
        ),
    )