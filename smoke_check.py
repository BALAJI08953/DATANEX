import os
import tempfile
import uuid
from urllib.parse import parse_qs, urlparse

_test_data_dir=tempfile.TemporaryDirectory(prefix="datanex-smoke-")
os.environ["DATANEX_DATA_DIR"]=_test_data_dir.name
os.environ["DATANEX_ENV"]="development"
os.environ["DATANEX_SHOW_DEV_RESET_LINK"]="true"

from streamlit.testing.v1 import AppTest
from datanex import storage
from datanex.business_intel import assess_compatibility, recommendations
import pandas as pd

storage.init_db()
ok,_=storage.create_user("Smoke Tester","smoke@example.test","smoke-test-password-123","Smoke Workspace","Healthcare","Administrator")
assert ok
test_user=storage.authenticate("smoke@example.test","smoke-test-password-123")
assert test_user
sample=pd.DataFrame({
    "age":list(range(20,140)),
    "bmi":[18.0+(i%25)*0.7 for i in range(120)],
    "smoker":["yes" if i%4==0 else "no" for i in range(120)],
    "charges":[800.0+(i*137.5)+(4000 if i%4==0 else 0) for i in range(120)],
})
sample_id=uuid.uuid4().hex
sample_path=storage.UPLOAD_DIR/f"{test_user['id']}_{sample_id}.csv"
sample.to_csv(sample_path,index=False)
storage.save_dataset(test_user["id"],sample_id,"insurance.csv","Healthcare",sample_path)

app = AppTest.from_file("app.py", default_timeout=30).run()
assert not app.exception, [error.message for error in app.exception]
landing_copy="\n".join(element.value for element in app.markdown)
assert "Make your data" in landing_copy and "feature-card-blue" in landing_copy, "Vibrant owner-focused landing page did not render"
assert "class='orb'" not in landing_copy and "class='node" not in landing_copy, "Decorative landing symbols should stay removed"
assert any("create account" in button.label.lower() for button in app.button)
app.button[1].click().run()
assert not app.exception, [error.message for error in app.exception]
workspace = AppTest.from_file("app.py", default_timeout=30)
workspace.session_state["user"] = test_user
workspace.run()
assert not workspace.exception, [error.message for error in workspace.exception]
workspace.button(key="nav_upload_dataset").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
assert workspace.radio[0].value == "Business Mode", workspace.radio[0].value
assert workspace.session_state["page"] == "Upload Dataset"
workspace.button(key="nav_data_profiling").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
assert workspace.session_state["page"] == "Data Profiling"
for destination in ["ML Workspace", "Business Insights", "Predictions", "Model Comparison", "Experiment History", "Industry Analytics", "Document Intelligence", "Upload related files", "Reports", "Dataset History", "Settings", "Help and Documentation", "Security", "Change Password"]:
    key="nav_"+destination.lower().replace(" ","_")
    workspace.button(key=key).click().run()
    assert not workspace.exception, (destination, [error.message for error in workspace.exception])
    assert workspace.session_state["page"] == destination, (destination, workspace.session_state["page"])
insurance = pd.DataFrame({"age":[21,32,45],"bmi":[20.1,25.4,31.2],"smoker":["no","yes","no"],"charges":[1200.0,5400.0,3300.0]})
fit=assess_compatibility(insurance,"Healthcare")
assert fit["domain"]=="Healthcare insurance costs", fit
assert any("charges" in item["Finding"] for item in recommendations(insurance,"Healthcare"))
workspace.button(key="nav_business_insights").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
assert "Healthcare insurance costs" in workspace.selectbox(key="business_analysis_context").options
workspace.button(key="nav_ml_workspace").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
next(button for button in workspace.form_submit_button if button.label=="Check against past records").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
assert workspace.session_state.get("model_result"), "Model evaluation did not produce a result"
assert storage.list_experiments(test_user["id"],sample_id), "Experiment summary did not persist"
workspace.button(key="nav_predictions").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
next(button for button in workspace.form_submit_button if button.label=="Generate estimate").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
assert any("What this means for your example" in item.value for item in workspace.markdown), "Prediction is missing its plain-language explanation"
assert any("How close were similar estimates in the past?" in item.value for item in workspace.markdown), "Prediction is missing its past-accuracy explanation"
workspace.button(key="nav_model_comparison").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
workspace.button(key="nav_experiment_history").click().run()
assert not workspace.exception, [error.message for error in workspace.exception]
recovery = AppTest.from_file("app.py", default_timeout=30)
recovery.session_state["auth_mode"] = "Sign in"
recovery.run()
next(button for button in recovery.button if button.label=="Forgot password?").click().run()
assert not recovery.exception, [error.message for error in recovery.exception]
assert recovery.radio[0].value == "Forgot password", recovery.radio[0].value
next(widget for widget in recovery.text_input if widget.label=="Account email").set_value("smoke@example.test")
next(button for button in recovery.form_submit_button if button.label=="Send reset instructions").click().run()
assert not recovery.exception, [error.message for error in recovery.exception]
reset_url=next(widget.value for widget in recovery.code if "reset_token=" in widget.value)
token=parse_qs(urlparse(reset_url).query)["reset_token"][0]
reset_page=AppTest.from_file("app.py",default_timeout=30)
reset_page.query_params["reset_token"]=token
reset_page.run()
assert not reset_page.exception, [error.message for error in reset_page.exception]
next(widget for widget in reset_page.text_input if widget.label.startswith("New password")).set_value("new-smoke-password-456")
next(widget for widget in reset_page.text_input if widget.label=="Confirm new password").set_value("new-smoke-password-456")
next(button for button in reset_page.form_submit_button if button.label=="Reset password").click().run()
assert not reset_page.exception, [error.message for error in reset_page.exception]
assert storage.authenticate("smoke@example.test","new-smoke-password-456")
print("Landing, grouped navigation, insurance insights, ML prediction, experiment history, and complete password-reset flow passed smoke checks.")
