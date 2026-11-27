import { render, screen } from '@testing-library/react';
import App from './App';

test('renders OTONet Clinical Workstation header and navigation', () => {
  render(<App />);
  const brandElements = screen.getAllByText(/OTONet/i);
  expect(brandElements.length).toBeGreaterThan(0);
  expect(screen.getByText(/Dashboard/i)).toBeInTheDocument();
  expect(screen.getByText(/AI Scanner/i)).toBeInTheDocument();
  expect(screen.getByText(/Library/i)).toBeInTheDocument();
  expect(screen.getByText(/Prevention/i)).toBeInTheDocument();
});
