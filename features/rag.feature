Feature: PDF retrieval assistant
  As a document reader
  I want to ask questions about a PDF
  So that I can retrieve grounded answers

  Scenario: Formatting retrieved documents
    Given two retrieved PDF passages
    When the passages are formatted
    Then the answer contains "Document 1"
    And the answer contains "Document 2"

  Scenario: Missing PDF
    Given a PDF path that does not exist
    When the PDF is loaded
    Then the application reports "PDF file not found"

  Scenario: Empty question
    Given a RAG agent
    When I ask an empty question
    Then the application reports "Question cannot be empty"

  Scenario: Chat exit command
    Given a RAG chat session
    When I enter "quit"
    Then the chat session ends
