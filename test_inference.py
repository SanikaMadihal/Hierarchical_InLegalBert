"""
Phase 1 Validation — test the inference pipeline with sample legal texts.
Run from the project root:  python test_inference.py
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from model import load_model, predict


SAMPLE_TEXTS = [
    # --- Sample 1: short appeal-style text (likely REJECT) ---
    """
    The appellant has filed the present appeal challenging the order of the learned
    Single Judge dated 10.01.2023 whereby the writ petition filed by the appellant
    was dismissed. The appellant contends that the impugned order is erroneous in law.
    However, upon examination of the record, we find no infirmity in the order passed
    by the learned Single Judge. The appeal is without merit. There is no ground to
    interfere with the well-reasoned order. The appeal is accordingly dismissed.
    No order as to costs.
    """,

    # --- Sample 2: acceptance-style text ---
    """
    This is an appeal against the judgment and order passed by the High Court.
    The appellant-accused was convicted under Sections 302 and 201 of the Indian
    Penal Code. After careful examination of the evidence on record, we are of the
    view that the prosecution has failed to prove the case beyond reasonable doubt.
    The testimony of key witnesses is contradictory and unreliable. The circumstantial
    evidence does not form a complete chain establishing the guilt of the accused.
    The forensic evidence is inconclusive. In view of the above discussion, the
    appeal is allowed. The conviction and sentence passed by the High Court are
    set aside. The appellant is acquitted of all charges. The appellant, if in
    custody, shall be released forthwith.
    """,

    # --- Sample 3: longer procedural text ---
    """
    SUPREME COURT OF INDIA. Civil Appeal No. 1234 of 2022. The petitioner, a
    government employee, was terminated from service following a departmental inquiry.
    The inquiry officer found the petitioner guilty of misconduct. The disciplinary
    authority accepted the findings and imposed the punishment of removal from service.
    The petitioner challenged the order before the Central Administrative Tribunal,
    which upheld the order of removal. The High Court also dismissed the writ petition.
    The petitioner has now approached this Court. We have heard learned counsel for
    both parties and perused the record. The principles of natural justice were duly
    followed. The inquiry was conducted in accordance with the rules. The findings
    are based on evidence. We find no reason to interfere. The civil appeal is
    dismissed.
    """,

    # --- Sample 4: Very Long Document (>2000 words) to test chunking ---
    """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPELLATE JURISDICTION
    CRIMINAL APPEAL NO. 145 OF 2023

    BACKGROUND OF THE CASE
    The present criminal appeal is directed against the impugned judgment and final order 
    dated 14.05.2021 passed by the High Court of Judicature at Bombay, whereby the High 
    Court has dismissed the Criminal Appeal No. 455 of 2018 filed by the present appellant.
    The appellant was convicted by the Additional Sessions Judge, Pune, for the commission 
    of an offence punishable under Section 302 read with Section 34 of the Indian Penal 
    Code, 1860 (hereinafter referred to as "IPC"). He was sentenced to undergo imprisonment 
    for life and to pay a fine of Rs. 10,000/-, in default of which, to suffer rigorous 
    imprisonment for a further period of six months.

    PROSECUTION CASE
    The genesis of the prosecution case, as unfolded during the trial, is that on the fateful 
    night of 12th August 2015, the deceased, Mr. Rakesh Sharma, was returning home from his 
    workplace at around 10:30 PM. As he approached the desolate stretch near the municipal 
    garden in Shivaji Nagar, he was intercepted by three individuals, including the appellant. 
    It is alleged that an altercation ensued over a prior financial dispute concerning a sum 
    of Rs. 50,000/- borrowed by the appellant from the deceased. The verbal duel quickly 
    escalated into a physical scuffle. According to the prosecution, the appellant, who was 
    armed with a sharp-edged weapon (a knife), inflicted multiple stab wounds on the vital 
    parts of the deceased, including the chest, abdomen, and neck.

    The incident was allegedly witnessed by PW-1, an autorickshaw driver who had parked his 
    vehicle nearby for a tea break, and PW-2, a local night watchman guarding a nearby 
    construction site. Upon hearing the commotion and the cries for help, PW-1 and PW-2 
    rushed towards the spot. Seeing them approach, the assailants fled the scene in the cover 
    of darkness. The witnesses found the victim in a pool of blood, gasping for breath. 
    PW-1 immediately dialed the police emergency number and also informed the victim's brother 
    (PW-3), whose number was found in the victim's mobile phone.

    INVESTIGATION AND TRIAL
    The police arrived at the scene within twenty minutes, and the victim was rushed to the 
    Sassoon General Hospital. However, he was declared 'brought dead' by the attending medical 
    officer (PW-5). The autopsy report (Exhibit 24) prepared by Dr. Avinash (PW-6) confirmed 
    that the deceased had sustained five incised wounds and three stab injuries. The cause of 
    death was opined to be hemorrhagic shock due to the rupture of the left lung and the 
    descending aorta, directly corresponding to injury numbers 2 and 4 on the chest.

    The First Information Report (FIR No. 211/2015) was registered at the local police station 
    on the basis of the statement given by PW-1. During the course of the investigation, the 
    police arrested the appellant and his two accomplices within 48 hours. Pursuant to the 
    disclosure statement made by the appellant under Section 27 of the Indian Evidence Act, 
    1872, a blood-stained knife was recovered from a nearby bushes. The clothes worn by the 
    appellant at the time of the incident were also seized. The forensic science laboratory 
    (FSL) report confirmed that the blood group found on the knife and the appellant's clothes 
    matched that of the deceased (Blood Group 'O').

    After the completion of the investigation, a charge-sheet was filed against the accused 
    persons. The trial court, heavily relying on the eyewitness testimonies of PW-1 and PW-2, 
    corroborated by the medical evidence and the forensic reports, found the appellant guilt 
    of the charge under Section 302 of the IPC. The co-accused were convicted under Section 
    324 read with Section 34 of the IPC and sentenced to three years of imprisonment.

    ARGUMENTS OF THE APPELLANT
    Aggrieved by the conviction, the appellant preferred an appeal before the High Court. The 
    High Court, after re-appreciating the evidence, upheld the conviction and sentence of the 
    appellant, observing that the prosecution had proved its case beyond all reasonable doubt. 
    Hence, the present appeal before this Court.

    Learned Senior Counsel appearing on behalf of the appellant strenuously argued that the 
    courts below have committed a grave error in relying upon the testimonies of PW-1 and PW-2. 
    It was submitted that PW-1 is a chance witness whose presence at the scene of the 
    occurrence at that odd hour is highly doubtful and unnatural. Furthermore, it was contended 
    that there are material contradictions and major discrepancies in the statements of PW-1 
    and PW-2 regarding the sequence of events, the exact role played by each accused, and the 
    description of the weapon used. The defense also highlighted the absence of any independent 
    corroboration, ignoring the fact that the area was a residential neighborhood. 

    The learned counsel further argued that the recovery of the alleged weapon of offense is 
    vitiated as no independent panch witnesses were present during the recovery panchnama. 
    The defense posited that the entire prosecution story is a fabricated narrative designed 
    to falsely implicate the appellant due to the pre-existing animosity over the financial 
    dispute. Finally, it was alternatively pleaded that even if the prosecution case is 
    believed in its entirety, the incident occurred in the heat of passion upon a sudden 
    quarrel, without premeditation. Therefore, the case should fall under Exception 4 to 
    Section 300 of the IPC, and the conviction ought to be altered from Section 302 to 
    Section 304 Part II of the IPC.

    ARGUMENTS OF THE RESPONDENT-STATE
    Per contra, the learned Additional Advocate General appearing for the State vehemently 
    opposed the appeal and supported the concurrent findings of the courts below. It was 
    submitted that the evidence of PW-1 and PW-2 is clear, cogent, and trustworthy. The 
    minor discrepancies pointed out by the defense do not go to the root of the matter and 
    are natural variations that occur in the testimony of truthful witnesses over the passage 
    of time. The medical evidence perfectly corroborates the ocular testimony, detailing the 
    vicious nature of the attack which clearly indicates the intention to cause death. The 
    State contended that the sheer number of stab wounds and the force used to inflict them 
    on vital body parts completely negate the theory of sudden provocation or devoid of intent.

    COURT'S ANALYSIS
    We have carefully perused the entire record, including the judgments of the Trial Court 
    and the High Court, the ocular and documentary evidence, and considered the rival 
    submissions advanced by the learned counsel for the parties.

    The primary issue that merits our consideration in the present appeal is whether the 
    prosecution has been successful in proving the guilt of the appellant beyond a reasonable 
    doubt. It is a well-settled principle of criminal jurisprudence in our country that the 
    burden of proof rests entirely on the prosecution, and the accused is presumed innocent 
    until proven guilty. However, this Court has consistently held that minor contradictions, 
    inconsistencies, or embellishments, which do not strike at the core of the prosecution 
    case, should not be a ground to reject the evidence in its entirety. The maxim 'falsus in 
    uno, falsus in omnibus' is not applicable in India.

    Upon a scrupulous examination of the testimony of PW-1, we find no reason to discard his 
    evidence merely because he is termed a 'chance witness'. His explanation for his presence 
    near the incident spot – taking a break during his night shift as an autorickshaw driver – 
    is perfectly plausible and natural. His version is fully supported by PW-2, the night 
    watchman. There is no evidence on record to suggest that these witnesses had any underlying 
    motive to falsely implicate the appellant. The defense completely failed to shatter their 
    credibility during the extensive cross-examination. We find their testimonies to be 
    reliable and creditworthy.

    The medical evidence adduced by the prosecution (PW-6) unequivocally establishes the 
    homicidal nature of the death. The five incised wounds and three deep stab injuries on the 
    chest and neck corroborate the eyewitness account regarding the use of a sharp-edged weapon 
    and the ferocity of the assault. The forensic report linking the blood on the recovered 
    knife and the appellant's clothing to the deceased further fastens the guilt onto the 
    appellant, establishing an unbroken chain of circumstantial evidence complementing the 
    direct evidence.

    Regarding the alternative argument advanced by the learned counsel for the appellant to 
    bring the case within the ambit of Exception 4 to Section 300 of the IPC, we must 
    analyze whether the essential ingredients of the Exception are satisfied. Exception 4 
    requires four conditions: (i) it must be a sudden fight; (ii) there should be no 
    premeditation; (iii) the act must be done in a heat of passion; and (iv) the assailant 
    should not have taken undue advantage or acted in a cruel or unusual manner.

    In the factual matrix of the present case, while there may have been an initial verbal 
    altercation, the fact that the appellant came armed with a deadly weapon like a knife at 
    night clearly points towards a premeditated design. Furthermore, inflicting eight severe 
    blows on vital organs of an unarmed victim who was merely returning home cannot by any 
    stretch of imagination be termed as an act done in the heat of passion without taking 
    undue advantage. The appellant acted in an exceptionally cruel and brutal manner. The 
    nature of the injuries clearly manifests the intention to cause death, fulfilling the 
    criteria under Section 300 clause 'firstly' and 'thirdly'. Thus, the plea to dilute the 
    conviction to Section 304 Part II is wholly unsustainable and devoid of any merit.

    CONCLUSION
    In view of the detailed discussion and analysis above, we are of the considered opinion 
    that the prosecution has successfully established the guilt of the appellant beyond all 
    reasonable doubt. The findings recorded by the Trial Court and affirmed by the High Court 
    are based on a correct appreciation of the evidence and sound legal principles. We find no 
    infirmity, illegality, or perversity in the impugned judgment that would warrant any 
    interference by this Court in the exercise of its appellate jurisdiction.

    The criminal appeal is, accordingly, dismissed. The conviction and the sentence of life 
    imprisonment imposed on the appellant are hereby confirmed. The appellant is directed to 
    serve out the remainder of his sentence. Pending applications, if any, stand disposed of.
    """ + (" " * 100 + "The appellant is guilty.") * 100, # adding synthetic padding to ensure very large token count
]

def main():
    # Path to the trained weights
    weights_path = os.path.join(os.path.dirname(__file__), "best_model.pt")

    if not os.path.exists(weights_path):
        print(f"ERROR: Model weights not found at {weights_path}")
        sys.exit(1)

    # Load model (CPU)
    model, tokenizer, device = load_model(weights_path, device="cpu")

    print("\n" + "=" * 60)
    print("   INFERENCE PIPELINE VALIDATION")
    print("=" * 60)

    for i, text in enumerate(SAMPLE_TEXTS, 1):
        result = predict(text, model, tokenizer, device)
        status = "High Confidence" if result["confidence"] > 0.75 else "Needs Review"

        print(f"\n--- Sample {i} ---")
        print(f"Chunks generated: {result['num_chunks']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Status: {status}")

    print("\n" + "=" * 60)
    print("   VALIDATION COMPLETE  ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
