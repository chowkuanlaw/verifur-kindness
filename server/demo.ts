// Demo content. The sponsor, shelters and pets are FICTIONAL: the demo does not use or scrape
// PetFinder.my listings. A real deployment would load shelters and pets from PetFinder.my's own systems.

export const DEMO_CHALLENGE = {
  id: "kopi-paws-2027",
  name: "Kopi Paws Kindness Month",
  sponsor_name: "Kopi Paws Co.",
  sponsor_blurb: "A fictional café chain that puts part of its CSR budget into rescue pets. Every verified act of kindness releases money to shelters.",
  budget_rm: 5000,
};

export const DEMO_SHELTERS = [
  { id: "bukit-ekor", name: "Bukit Ekor Animal Rescue", state: "Selangor", lat: 3.0245, lng: 101.6183,
    blurb: "Fictional dog and cat rescue in Puchong, about 60 animals waiting." },
  { id: "kampung-meow", name: "Kampung Meow Shelter", state: "Selangor", lat: 3.0733, lng: 101.5185,
    blurb: "Fictional cat shelter in Shah Alam focused on neutering community cats." },
  { id: "second-wag", name: "Second Wag Rescue", state: "Selangor", lat: 2.9935, lng: 101.7874,
    blurb: "Fictional dog rescue in Kajang that rehabilitates injured strays." },
  { id: "lorong-paws", name: "Lorong Paws Home", state: "Penang", lat: 5.4141, lng: 100.3288,
    blurb: "Fictional mixed rescue in George Town run by volunteers." },
];

export const DEMO_PETS = [
  { id: "comot", shelter_id: "kampung-meow", name: "Comot", species: "cat", age_text: "2 years", colour: "#e8a04c",
    blurb: "Orange tabby who follows you around and talks back. Neutered and vaccinated." },
  { id: "tompok", shelter_id: "kampung-meow", name: "Tompok", species: "cat", age_text: "8 months", colour: "#f2f2f2",
    blurb: "White with black spots, loves feather toys and sunny windows." },
  { id: "belang", shelter_id: "bukit-ekor", name: "Belang", species: "cat", age_text: "5 years", colour: "#8a8a8a",
    blurb: "Calm grey tabby, good with older children. Has waited 14 months." },
  { id: "bobo", shelter_id: "bukit-ekor", name: "Bobo", species: "dog", age_text: "3 years", colour: "#c98b4e",
    blurb: "Local mixed breed, house-trained and great on a lead." },
  { id: "kiki", shelter_id: "second-wag", name: "Kiki", species: "dog", age_text: "1 year", colour: "#3b3b3b",
    blurb: "Black puppy rescued from a drain, now full of energy and kisses." },
  { id: "rambo", shelter_id: "second-wag", name: "Rambo", species: "dog", age_text: "7 years", colour: "#d9c3a0",
    blurb: "Gentle senior who walked again after surgery. Wants a quiet home." },
  { id: "mochi", shelter_id: "lorong-paws", name: "Mochi", species: "cat", age_text: "3 years", colour: "#f6e3c8",
    blurb: "Cream-coloured lap cat, shy for a day and then your best friend." },
  { id: "sushi", shelter_id: "lorong-paws", name: "Sushi", species: "dog", age_text: "4 years", colour: "#a0522d",
    blurb: "Brown local dog who loves the beach and gets along with cats." },
];

/** Myth-buster quiz. Answers are general pet-care facts; each question shows a short explanation after answering. */
export const QUIZ = [
  { id: "q1", text: "Most pets in shelters were given up because they have behaviour problems.",
    answer: false, explain: "Many are given up because of their owner's circumstances, such as moving house, a new baby or the cost of care." },
  { id: "q2", text: "Local mixed-breed dogs and cats are less healthy than pedigree pets.",
    answer: false, explain: "Mixed breeds are not less healthy as a group. Some pedigree breeds carry inherited conditions." },
  { id: "q3", text: "Neutering automatically makes a pet fat and lazy.",
    answer: false, explain: "Weight depends on food and exercise. A neutered pet may need slightly less food, and that is easy to adjust." },
  { id: "q4", text: "A saucer of milk is a good treat for an adult cat.",
    answer: false, explain: "Many adult cats cannot digest milk well, and it can upset their stomach. Water is best." },
  { id: "q5", text: "An older pet can bond closely with a new family.",
    answer: true, explain: "Adult and senior pets bond well, and their personality is already known, which helps you find the right match." },
  { id: "q6", text: "Indoor-only cats never need vaccinations.",
    answer: false, explain: "Vets still recommend core vaccinations for indoor cats, as some diseases can come in on shoes or clothes." },
  { id: "q7", text: "A wagging tail always means a dog is happy.",
    answer: false, explain: "Tail wagging can also mean excitement, nervousness or stress. Look at the whole body." },
];
export const QUIZ_LENGTH = 5;
