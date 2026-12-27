document.querySelector("form").addEventListener("submit", function(event) {

    const totalSqft = Number(document.querySelector('[name="total_sqft"]').value);
    const bhk = Number(document.querySelector('[name="bhk"]').value);
    const bath = Number(document.querySelector('[name="bath"]').value);
    const balcony = Number(document.querySelector('[name="balcony"]').value);

    if (totalSqft <= 0 || bhk <= 0 || bath <= 0 || balcony < 0) {
        alert("Please enter valid house details.");
        event.preventDefault();
    }

});
