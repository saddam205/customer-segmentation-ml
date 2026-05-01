// Theme Toggle Functionality
document.addEventListener('DOMContentLoaded', function() {
  const themeToggle = document.getElementById('themeToggle');
  const themeIcon = document.getElementById('themeIcon');
  const themeText = document.getElementById('themeText');
  const body = document.body;

  // Check for saved theme preference or default to light
  const savedTheme = localStorage.getItem('theme') || 'light';
  if (savedTheme === 'dark') {
    body.classList.add('dark-mode');
    themeIcon.textContent = '☀️';
    themeText.textContent = 'Light Mode';
  }

  themeToggle.addEventListener('click', function() {
    body.classList.toggle('dark-mode');
    
    if (body.classList.contains('dark-mode')) {
      themeIcon.textContent = '☀️';
      themeText.textContent = 'Light Mode';
      localStorage.setItem('theme', 'dark');
    } else {
      themeIcon.textContent = '🌙';
      themeText.textContent = 'Dark Mode';
      localStorage.setItem('theme', 'light');
    }
  });
});

// Notification System
function showNotification(message, type = 'info') {
  const notificationArea = document.getElementById('notificationArea');
  const notification = document.createElement('div');
  notification.className = `notification notification-${type}`;
  notification.innerHTML = `
    <div class="notification-content">
      <i class="fas fa-${type === 'success' ? 'check-circle' : type === 'error' ? 'exclamation-circle' : 'info-circle'}"></i>
      <span>${message}</span>
    </div>
    <button class="notification-close" onclick="this.parentElement.remove()">
      <i class="fas fa-times"></i>
    </button>
  `;
  
  notificationArea.appendChild(notification);
  
  // Auto-remove after 5 seconds
  setTimeout(() => {
    if (notification.parentElement) {
      notification.remove();
    }
  }, 5000);
}

// Add notification styles
const notificationStyles = `
<style>
.notification {
  background: white;
  border-radius: 8px;
  padding: 1rem;
  margin-bottom: 0.5rem;
  box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
  border-left: 4px solid #667eea;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  animation: slideIn 0.3s ease;
}

.notification-success {
  border-left-color: #28a745;
}

.notification-error {
  border-left-color: #dc3545;
}

.notification-warning {
  border-left-color: #ffc107;
}

.notification-content {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex: 1;
}

.notification-close {
  background: none;
  border: none;
  color: #666;
  cursor: pointer;
  padding: 0.25rem;
  border-radius: 4px;
  transition: all 0.3s ease;
}

.notification-close:hover {
  background: #f8f9fa;
  color: #333;
}

@keyframes slideIn {
  from {
    transform: translateX(100%);
    opacity: 0;
  }
  to {
    transform: translateX(0);
    opacity: 1;
  }
}

body.dark-mode .notification {
  background: #2d3748;
  color: white;
}

body.dark-mode .notification-close:hover {
  background: #4a5568;
}
</style>
`;

document.head.insertAdjacentHTML('beforeend', notificationStyles);

// Add this JavaScript to your existing script section
document.addEventListener('DOMContentLoaded', function() {
  const showAllDetailsBtn = document.getElementById('showAllDetailsBtn');
  const allDetailsContainer = document.getElementById('allDetailsContainer');
  const closeDetailsBtn = document.getElementById('closeDetailsBtn');
  const detailsGrid = document.getElementById('detailsGrid');

  // Show all customer details
  showAllDetailsBtn.addEventListener('click', async function() {
    // Show loading state
    detailsGrid.innerHTML = `
      <div style="grid-column: 1 / -1; text-align: center; padding: 40px;">
        <div class="loading-dots"></div>
        <p style="color: var(--text-secondary); margin-top: 16px;">Loading customer details...</p>
      </div>
    `;
    
    allDetailsContainer.style.display = 'block';
    
    try {
      // Fetch all customer data (you'll need to create this endpoint)
      const response = await fetch('/get_all_customers');
      const customers = await response.json();
      
      if (customers.ok && customers.data) {
        displayAllCustomers(customers.data);
      } else {
        detailsGrid.innerHTML = `
          <div style="grid-column: 1 / -1; text-align: center; padding: 40px;">
            <i class="fas fa-exclamation-triangle" style="font-size: 3rem; color: var(--warning-color); margin-bottom: 16px;"></i>
            <p style="color: var(--text-secondary);">Unable to load customer data</p>
          </div>
        `;
      }
    } catch (error) {
      console.error('Error loading customer details:', error);
      detailsGrid.innerHTML = `
        <div style="grid-column: 1 / -1; text-align: center; padding: 40px;">
          <i class="fas fa-exclamation-circle" style="font-size: 3rem; color: var(--danger-color); margin-bottom: 16px;"></i>
          <p style="color: var(--text-secondary);">Error loading customer data</p>
        </div>
      `;
    }
  });

  // Close details container
  closeDetailsBtn.addEventListener('click', function() {
    allDetailsContainer.style.display = 'none';
  });

  // Function to display all customers
  function displayAllCustomers(customers) {
    detailsGrid.innerHTML = '';
    
    customers.forEach(customer => {
      const customerCard = document.createElement('div');
      customerCard.className = 'customer-card';
      customerCard.innerHTML = `
        <div class="customer-header">
          <span class="customer-id">${customer.CustomerID}</span>
          <span class="customer-segment" style="background: ${getSegmentColor(customer.Segment)}">
            Segment ${customer.Segment}
          </span>
        </div>
        <div class="customer-details">
          <div class="detail-item">
            <span class="detail-label">Recency</span>
            <span class="detail-value">${customer.Recency}</span>
          </div>
          <div class="detail-item">
            <span class="detail-label">Frequency</span>
            <span class="detail-value">${customer.Frequency}</span>
          </div>
          <div class="detail-item">
            <span class="detail-label">Monetary</span>
            <span class="detail-value">$${customer.Monetary.toFixed(2)}</span>
          </div>
          <div class="detail-item">
            <span class="detail-label">Last Updated</span>
            <span class="detail-value">${new Date().toLocaleDateString()}</span>
          </div>
        </div>
      `;
      
      // Add click event to predict for this customer
      customerCard.addEventListener('click', function() {
        document.getElementById('customer_id').value = customer.CustomerID;
        document.getElementById('byIdForm').dispatchEvent(new Event('submit'));
        allDetailsContainer.style.display = 'none';
      });
      
      detailsGrid.appendChild(customerCard);
    });
  }

  // Helper function to get segment colors
  function getSegmentColor(segment) {
    const colors = {
      0: '#3b82f6', // Blue
      1: '#10b981', // Green
      2: '#f59e0b', // Amber
      3: '#ef4444', // Red
      4: '#8b5cf6', // Purple
      5: '#ec4899', // Pink
      6: '#06b6d4', // Cyan
      7: '#84cc16'  // Lime
    };
    return colors[segment] || '#6b7280'; // Default gray
  }
});