\# Frontend Plan



\*\*Owner:\*\* Siyu Liu (@Siyu-Liu123)



\## Goal



Build a user-friendly hotel cancellation prediction interface that supports informed reservation management decisions.



\## Implemented Tasks



\- Build a web interface using Flask, HTML, and CSS.

\- Collect booking information, including hotel type, arrival date, lead time, deposit type, market segment, and ADR. Align all fields with the API input schema.

\- Send booking information to the prediction API and display the cancellation probability and risk level.

\- Display up to five contributing factors returned by the /predict endpoint, including their direction and magnitude, without loading the model directly.

\- Provide suggested actions based on the predicted risk level.

\- Configure the API address through the API\_URL environment variable.

\- Handle invalid inputs, API failures, and timeouts with user-friendly error messages.

\- Add eight automated frontend unit tests.

\- Containerize the frontend as a separate Docker service using Gunicorn.

\- Integrate the frontend into Docker Compose and the CD pipeline.



\## Final Improvements



\- Display default booking assumptions to improve prediction transparency.

\- Add frontend integration tests using the real prediction API.

\- Include frontend integration tests in the CI pipeline.



\## Integration



\- Docker service name: frontend.

\- Frontend port: 8501.

\- Docker API URL: http://api:8000.

\- Prediction endpoint: POST /predict.

\- Health check endpoint: GET /health.

