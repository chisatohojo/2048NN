from scripts.analyze_phase68_portable import StudentT


def test_student_t_df4_closed_form_reference():
    assert abs(StudentT.ppf(0.975, 4) - 2.7764451051977987) < 1e-10
