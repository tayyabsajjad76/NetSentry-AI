import streamlit as st

from services import history_service

st.title("Detection History")
history = history_service.load()
if history.empty:
    st.info("No detections recorded yet.")
    st.stop()

first, second, third, fourth = st.columns(4)
text = first.text_input("Search")
classes = second.multiselect("Classification", sorted(history["Classification"].unique()))
categories = third.multiselect("Attack category", sorted(history["Attack Category"].unique()))
models = fourth.multiselect("Model", sorted(history["Model"].unique()))

view = history
for column, chosen in (("Classification", classes), ("Attack Category", categories),
                       ("Model", models)):
    if chosen:
        view = view[view[column].isin(chosen)]
if text:
    match = view.astype(str).apply(lambda c: c.str.contains(text, case=False, regex=False))
    view = view[match.any(axis=1)]

left, right = st.columns(2)
sort_by = left.selectbox("Sort by", list(history.columns))
ascending = right.radio("Order", ["Descending", "Ascending"], horizontal=True) == "Ascending"
view = view.sort_values(sort_by, ascending=ascending)

st.caption(f"{len(view):,} of {len(history):,} records (table shows up to 5,000)")
st.dataframe(view.head(5000), width="stretch", hide_index=True)
st.download_button("Export filtered records (CSV)", view.to_csv(index=False),
                   "detection_history.csv", "text/csv")

with st.expander("Delete history"):
    sure = st.checkbox("I understand this permanently deletes all records")
    if st.button("Delete all", disabled=not sure):
        history_service.clear()
        st.rerun()
